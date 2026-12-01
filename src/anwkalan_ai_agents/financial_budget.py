"""Persistent pre-dispatch reservations for trusted, bounded model transports.

Amounts are integer micro-USD (one million per USD). Prices are explicit
operator-approved ceilings, not automatically retrieved market prices.
An uncertain request retains its full reservation until reconciliation.
"""
from dataclasses import dataclass
from uuid import uuid4
from .missions import MissionStore, MissionConflict, _identifier, _encode

class FundsUnavailable(MissionConflict):
    pass

def _int(value,low,high):
    if type(value) is not int or not low<=value<=high:
        raise ValueError("Invalid budget amount or token count")
    return value

@dataclass(frozen=True)
class Tariff:
    revision: str
    input_per_million: int
    output_per_million: int

    def __post_init__(self):
        _identifier(self.revision)
        _int(self.input_per_million,0,10**12)
        _int(self.output_per_million,0,10**12)
        if not self.input_per_million or not self.output_per_million:
            raise ValueError("Positive conservative rates required")

    def estimate(self,input_tokens,output_tokens):
        i=_int(input_tokens,0,10**8)
        o=_int(output_tokens,0,10**8)
        return (i*self.input_per_million+o*self.output_per_million+999999)//1000000

@dataclass(frozen=True)
class Reservation:
    mission_id: str
    call_id: str
    token: str
    reserved_microusd: int

class FinancialStore(MissionStore):
    def __init__(self,path,**kwargs):
        super().__init__(path,**kwargs)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS financial_accounts (
                    tenant TEXT PRIMARY KEY, cap INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS financial_missions (
                    mission_id TEXT PRIMARY KEY REFERENCES missions(id),
                    cap INTEGER NOT NULL, tariff_revision TEXT NOT NULL,
                    input_rate INTEGER NOT NULL, output_rate INTEGER NOT NULL,
                    max_input INTEGER NOT NULL, max_output INTEGER NOT NULL,
                    max_calls INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS financial_calls (
                    mission_id TEXT NOT NULL REFERENCES financial_missions(mission_id),
                    call_id TEXT NOT NULL, token TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL, reserved INTEGER NOT NULL,
                    input_limit INTEGER NOT NULL, output_limit INTEGER NOT NULL,
                    actual INTEGER, evidence_ref TEXT,
                    PRIMARY KEY(mission_id,call_id)
                );
            """)

    def configure_account(self,*,tenant,cap_microusd):
        """Trusted operator only. No automatic refill or reset."""
        tenant=_identifier(tenant)
        cap=_int(cap_microusd,1,10**15)
        with self._tx() as db:
            db.execute("""INSERT INTO financial_accounts(tenant,cap) VALUES(?,?)
                ON CONFLICT(tenant) DO UPDATE SET cap=excluded.cap""",(tenant,cap))

    def authorize_mission(self,*,tenant,mission_id,cap_microusd,tariff,max_input,max_output,max_calls):
        if not isinstance(tariff,Tariff):
            raise ValueError("Approved tariff required")
        values=(_int(cap_microusd,1,10**15),tariff.revision,tariff.input_per_million,
                tariff.output_per_million,_int(max_input,1,1000000),_int(max_output,1,100000),
                _int(max_calls,1,12))
        with self._tx() as db:
            row=db.execute("SELECT status FROM missions WHERE tenant=? AND id=?",(tenant,mission_id)).fetchone()
            if row is None:
                raise KeyError("Mission not found")
            if not db.execute("SELECT 1 FROM financial_accounts WHERE tenant=?",(tenant,)).fetchone():
                raise FundsUnavailable("No authorized account")
            old=db.execute("""SELECT cap,tariff_revision,input_rate,output_rate,max_input,max_output,max_calls
                FROM financial_missions WHERE mission_id=?""",(mission_id,)).fetchone()
            if old:
                if tuple(old)!=values:
                    raise MissionConflict("Mission financial authorization immutable")
                return
            if row["status"]!="queued":
                raise MissionConflict("Authorize before claim")
            db.execute("INSERT INTO financial_missions VALUES(?,?,?,?,?,?,?,?)",(mission_id,*values))

    @staticmethod
    def _charged(db,where,args):
        return db.execute(f"""SELECT COALESCE(SUM(CASE WHEN c.status='settled' THEN c.actual
            ELSE c.reserved END),0) FROM financial_calls c JOIN missions m ON m.id=c.mission_id
            WHERE {where}""",args).fetchone()[0]

    def reserve(self,lease,*,call_id,input_limit,output_limit,expected_tariff=None):
        call_id=_identifier(call_id)
        i=_int(input_limit,1,1000000)
        o=_int(output_limit,1,100000)
        with self._tx() as db:
            row=self._active(db,lease,self.clock())
            if row["cancel_requested"]:
                raise FundsUnavailable("Mission cancelled")
            if row["harness"]!=lease.harness or row["payload"]!=_encode(lease.payload,65536):
                raise FundsUnavailable("Lease task or route differs from persisted mission")
            limits=db.execute("SELECT * FROM financial_missions WHERE mission_id=?",(lease.mission_id,)).fetchone()
            if limits is None:
                raise FundsUnavailable("Mission not financially authorized")
            account=db.execute("SELECT cap FROM financial_accounts WHERE tenant=?",(row["tenant"],)).fetchone()
            if account is None:
                raise FundsUnavailable("Account unavailable")
            if i>limits["max_input"] or o>limits["max_output"]:
                raise FundsUnavailable("Token ceiling exceeded")
            prior=db.execute("SELECT status FROM financial_calls WHERE mission_id=? AND call_id=?",
                             (lease.mission_id,call_id)).fetchone()
            if prior:
                raise FundsUnavailable("Call already reserved; never redispatch")
            count=db.execute("SELECT count(*) FROM financial_calls WHERE mission_id=?",(lease.mission_id,)).fetchone()[0]
            if count>=limits["max_calls"]:
                raise FundsUnavailable("Call ceiling exceeded")
            if db.execute("SELECT 1 FROM financial_calls WHERE mission_id=? AND status!='settled'",(lease.mission_id,)).fetchone():
                raise FundsUnavailable("Prior charge not reconciled")
            tariff=Tariff(limits["tariff_revision"],limits["input_rate"],limits["output_rate"])
            if expected_tariff is not None and tariff!=expected_tariff:
                raise FundsUnavailable("Tariff differs from approved profile")
            amount=tariff.estimate(i,o)
            tenant_total=self._charged(db,"m.tenant=?",(row["tenant"],))
            mission_total=self._charged(db,"c.mission_id=?",(lease.mission_id,))
            if tenant_total+amount>account["cap"] or mission_total+amount>limits["cap"]:
                raise FundsUnavailable("Financial ceiling exceeded")
            token=str(uuid4())
            db.execute("INSERT INTO financial_calls VALUES(?,?,?,'reserved',?,?,?,NULL,NULL)",
                       (lease.mission_id,call_id,token,amount,i,o))
            return Reservation(lease.mission_id,call_id,token,amount)

    def settle(self,reservation,*,input_tokens,output_tokens,evidence_ref):
        """Record reported usage even after lease loss; never publish a draft.
        An overrun is recorded rather than hidden or rolled back.
        """
        evidence_ref=_identifier(evidence_ref)
        i=_int(input_tokens,0,10**8)
        o=_int(output_tokens,0,10**8)
        if i+o==0:
            raise ValueError("Zero usage is not evidence of no charge")
        with self._tx() as db:
            row=db.execute("""SELECT c.*, f.tariff_revision,f.input_rate,f.output_rate
                FROM financial_calls c JOIN financial_missions f ON f.mission_id=c.mission_id
                WHERE c.mission_id=? AND c.call_id=? AND c.token=?""",
                (reservation.mission_id,reservation.call_id,reservation.token)).fetchone()
            if row is None:
                raise FundsUnavailable("Unknown reservation")
            actual=Tariff(row["tariff_revision"],row["input_rate"],row["output_rate"]).estimate(i,o)
            if row["status"]=="settled":
                if row["actual"]!=actual or row["evidence_ref"]!=evidence_ref:
                    raise MissionConflict("Conflicting settlement")
                return actual
            db.execute("""UPDATE financial_calls SET status='settled',actual=?,evidence_ref=?
                WHERE token=?""",(actual,evidence_ref,reservation.token))
            # If transport violated its bound, freeze new spending for this
            # account until explicit operator review. Retain the actual debit.
            if i>row["input_limit"] or o>row["output_limit"]:
                tenant=db.execute("SELECT tenant FROM missions WHERE id=?",(reservation.mission_id,)).fetchone()[0]
                db.execute("UPDATE financial_accounts SET cap=0 WHERE tenant=?",(tenant,))
            return actual

    def summary(self,*,tenant):
        with self._db() as db:
            db.execute("BEGIN")
            a=db.execute("SELECT cap FROM financial_accounts WHERE tenant=?",(tenant,)).fetchone()
            if a is None:
                raise KeyError("Account not found")
            row=db.execute("""SELECT COALESCE(SUM(CASE WHEN c.status='settled' THEN c.actual ELSE 0 END),0),
                COALESCE(SUM(CASE WHEN c.status='reserved' THEN c.reserved ELSE 0 END),0),
                COUNT(CASE WHEN c.status='reserved' THEN 1 END)
                FROM financial_calls c JOIN missions m ON m.id=c.mission_id WHERE m.tenant=?""",(tenant,)).fetchone()
            return {"cap_microusd":a["cap"],"settled_microusd":row[0],"reserved_microusd":row[1],
                    "unreconciled_calls":row[2],"remaining_microusd":max(0,a["cap"]-row[0]-row[1])}

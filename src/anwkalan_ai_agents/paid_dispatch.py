"""Pre-dispatch guard for a reviewed single-call transport.

No provider SDK is enabled by this module. The transport must enforce its
declared input/output ceilings, disable hidden retries and supply usage.
"""
from dataclasses import dataclass
from typing import Protocol
from .financial_budget import FinancialStore, FundsUnavailable
from .missions import Lease

@dataclass(frozen=True)
class CallReceipt:
    draft: str
    input_tokens: int
    output_tokens: int
    evidence_ref: str

class BoundedTransport(Protocol):
    route: str
    def invoke(self, *, input_limit: int, output_limit: int) -> CallReceipt: ...

class DispatchUncertain(RuntimeError):
    pass

def dispatch_once(store: FinancialStore, lease: Lease, *, call_id: str,
                  input_limit: int, output_limit: int,
                  transport: BoundedTransport, expected_tariff=None) -> CallReceipt:
    if transport.route != lease.harness:
        raise FundsUnavailable("Transport does not match mission")
    reservation=store.reserve(lease,call_id=call_id,input_limit=input_limit,
                              output_limit=output_limit,expected_tariff=expected_tariff)
    try:
        receipt=transport.invoke(input_limit=input_limit,output_limit=output_limit)
        if not isinstance(receipt,CallReceipt):
            raise ValueError("Usage receipt missing")
        store.settle(reservation,input_tokens=receipt.input_tokens,
                     output_tokens=receipt.output_tokens,evidence_ref=receipt.evidence_ref)
    except Exception:
        # A transport failure is not evidence that the provider did not bill.
        # Keep the durable hold and never retry the call automatically.
        raise DispatchUncertain("Provider execution or settlement uncertain") from None
    if receipt.input_tokens>input_limit or receipt.output_tokens>output_limit:
        raise FundsUnavailable("Transport exceeded authorized bounds")
    if not isinstance(receipt.draft,str) or not receipt.draft.strip() or len(receipt.draft)>16000:
        raise DispatchUncertain("Invalid draft; usage accounted")
    return receipt

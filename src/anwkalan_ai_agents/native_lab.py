"""Native SDKs, scripted models and real deterministic Engine. Offline only."""
import json
import os
from pathlib import Path
from .engine_tools import ToolContext, build_engine_tools
from .memory import MemoryStore, MemoryScope, memory_context
from .harnesses.base import HarnessResult, HarnessUnavailable
from .harnesses.budget import RunLimits

METHOD="ANW_LAB_METHOD: demander un indice sans donner la solution."

def scope(task):
    # Only deterministic expression verification; no fabricated learner history.
    return build_engine_tools(ToolContext(task.assistance_allowed,task.autonomy_check,
        frozenset({"math.verify"})),max_calls=2)

def prepare(task):
    # This fixed, nonpersonal fixture is operator-approved laboratory data.
    root=Path(os.environ["AGENTS_LAB_STATE"])
    store=MemoryStore(root/"memory.db")
    sc=MemoryScope(os.environ["AGENTS_LAB_TENANT"],
                   read_kinds=frozenset({"procedural"}),write_kinds=frozenset({"procedural"}))
    try:
        store.remember(sc,kind="procedural",source_type="approved_method",
            source_ref="native-lab-v1",idempotency_key="native-lab-method-v1",
            content=METHOD,ttl_seconds=86400)
    except Exception:
        # A conflicting or expired fixture is not silently overwritten.
        if not any(x["content"]==METHOD for x in store.recall(sc,kind="procedural")):
            raise
    context=memory_context(store,sc,kinds=["procedural"])
    data=task.model_dump(mode="json")
    data["learner_message"]=json.dumps({"learner_message":task.learner_message,
        "untrusted_memory":json.loads(context)},ensure_ascii=False)
    return type(task).model_validate(data)

class NativeLab:
    capabilities=frozenset({"draft_text","native_tools"})
    def __init__(self,name):
        self.name=name
        self.usage=None
    def observe(self,calls,inp,out):
        self.usage={"source":"synthetic","model_calls":calls,"input_tokens":inp,"output_tokens":out}
    def run(self,task):
        if os.environ.get("AGENTS_NATIVE_LAB")!="1":
            raise HarnessUnavailable("Explicit native lab required")
        task=prepare(task)
        limits=RunLimits(max_model_calls=3,max_output_tokens=256,max_observed_tokens=2000,timeout_seconds=25)
        if self.name=="openai":
            from agents import Model, ModelResponse, Usage
            from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
            from .harnesses.openai_runner import OpenAIHarness
            class Scripted(Model):
                calls=0
                async def get_response(self,system_instructions,input,model_settings,tools,output_schema,handoffs,tracing,**kwargs):
                    self.calls+=1
                    assert {t.name for t in tools}=={"math_verify"}
                    assert "ANW_LAB_METHOD" in json.dumps(input,default=str)
                    if self.calls==1:
                        output=[ResponseFunctionToolCall(type="function_call",name="math_verify",
                            call_id="native_math",arguments='{"left":"2+2","right":"4"}')]
                    else:
                        assert self.calls==2 and '"equivalent": true' in json.dumps(input,default=str).replace('\\"','"')
                        output=[ResponseOutputMessage(id="native_msg",type="message",role="assistant",status="completed",
                            content=[ResponseOutputText(type="output_text",text="Vérifie le calcul étape par étape.",annotations=[])])]
                    return ModelResponse(output=output,usage=Usage(requests=1,input_tokens=20,output_tokens=10),response_id=None)
                def stream_response(self,*args,**kwargs):
                    raise AssertionError("No streaming")
            return OpenAIHarness(Scripted,scope,model_label="scripted-offline",
                limits=limits,usage_observer=self.observe).run(task)
        if self.name=="google_adk":
            from google.adk.models.base_llm import BaseLlm
            from google.adk.models.llm_response import LlmResponse
            from google.genai import types
            from .harnesses.google_adk import GoogleADKHarness
            class Scripted(BaseLlm):
                model:str="scripted-offline"
                calls:int=0
                async def generate_content_async(self,llm_request,stream=False):
                    self.calls+=1
                    serialized=json.dumps([c.model_dump(mode="json") for c in llm_request.contents])
                    assert "ANW_LAB_METHOD" in serialized
                    assert set(llm_request.tools_dict)=={"math_verify"}
                    if self.calls==1:
                        parts=[types.Part(function_call=types.FunctionCall(name="math_verify",
                            args={"left":"2+2","right":"4"},id="native_math"))]
                    else:
                        assert self.calls==2 and '"equivalent": true' in serialized
                        parts=[types.Part(text="Contrôle ton résultat par un calcul simple.")]
                    yield LlmResponse(content=types.Content(role="model",parts=parts),partial=False,
                        finish_reason=types.FinishReason.STOP,
                        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=20,
                            candidates_token_count=10,thoughts_token_count=2,total_token_count=32))
            return GoogleADKHarness(Scripted,scope,model_label="scripted-offline",
                limits=limits,usage_observer=self.observe).run(task)
        if self.name=="deepseek":
            from .native_deepseek_lab import run_deepseek
            result=run_deepseek(task)
            self.observe(2,40,20)
            return result
        raise HarnessUnavailable("Unknown lab route")

def build_openai(): return NativeLab("openai")
def build_google(): return NativeLab("google_adk")
def build_deepseek(): return NativeLab("deepseek")

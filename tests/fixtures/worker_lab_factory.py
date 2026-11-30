"""Synthetic harness, no network or credentials."""
import time
import os
from anwkalan_ai_agents.harnesses.base import HarnessResult,HarnessUnavailable

class Synthetic:
    name="openai"
    capabilities=frozenset({"draft_text"})
    def run(self,task):
        assert "UNRELATED_TEST_SECRET" not in os.environ
        if task.learner_message=="sleep":
            time.sleep(30)
        if task.learner_message=="fail":
            raise HarnessUnavailable("private upstream secret")
        return HarnessResult(self.name,"synthetic","Compte chaque objet une fois.","completed")

def build():
    return Synthetic()

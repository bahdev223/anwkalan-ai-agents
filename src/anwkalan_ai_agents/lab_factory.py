"""Explicit synthetic factories. Never contact external services."""
from .harnesses.base import HarnessResult

class LabHarness:
    capabilities=frozenset({"draft_text"})
    def __init__(self,name):
        self.name=name
    def run(self,task):
        text=("Compte chaque objet une seule fois." if self.name=="lab_draft"
              else "Brouillon de conseil : vérifier le dénombrement.")
        return HarnessResult(self.name,"synthetic-offline",text,"completed",False)

def build_draft():
    return LabHarness("lab_draft")

def build_review():
    return LabHarness("lab_review")

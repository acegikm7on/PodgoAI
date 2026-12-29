"""Optional per-job protocol evidence; unknown is never reported as success."""
from contextvars import ContextVar
OBSERVER = ContextVar("podgo_command_observer", default=None)

def notify(stage, opcode, transaction, **details):
    observer = OBSERVER.get()
    if observer is not None:
        observer({"stage": stage, "opcode": opcode, "transaction": transaction, **details})

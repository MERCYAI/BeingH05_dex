"""Independent arm/hand flow model; lightweight imports for config preparation."""

__all__ = ["HandExpertConfig", "HandActionExpert", "JointHandBranch"]


def __getattr__(name):
    if name in ("HandExpertConfig", "HandActionExpert"):
        from . import expert
        return getattr(expert, name)
    if name == "JointHandBranch":
        from .joint import JointHandBranch
        return JointHandBranch
    raise AttributeError(name)

"""Stands in for the compiled module pointops_cuda, which LHM++ imports but its released model does not use."""
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    def missing(*_, **__):
        raise RuntimeError("pointops_cuda." + name + " is not installed")
    return missing

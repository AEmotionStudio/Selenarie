"""Stands in for the compiled module diff_gaussian_rasterization, which LHM++ imports but its released model does not use."""
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    def missing(*_, **__):
        raise RuntimeError("diff_gaussian_rasterization." + name + " is not installed")
    return missing

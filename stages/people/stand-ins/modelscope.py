"""Stands in for modelscope, which LHM++ would otherwise install by itself at every start. Nothing is downloaded while it runs."""


def snapshot_download(*_, **__):
    raise RuntimeError("the models are fetched beforehand, not while LHM++ runs")

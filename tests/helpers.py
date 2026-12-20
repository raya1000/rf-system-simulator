"""Build small schemcap-circuit netlists in tests."""

from rfsim.netlist import parse


def element(refdes, type_, pins, **props):
    return {"refdes": refdes, "type": type_,
            "pins": [{"number": i + 1, "name": name, "net": net} for i, (name, net) in enumerate(pins)],
            "props": {k: str(v) for k, v in props.items()}}


def source(refdes, net, freq, power):
    return element(refdes, "vsin", [("+", net), ("-", "0")], freq=freq, power=power)


def netlist(*elements, directives=""):
    nets = sorted({p["net"] for e in elements for p in e["pins"]})
    return parse({"format": "schemcap-circuit", "version": 1, "title": "test", "ground": "0",
                  "nets": nets, "elements": list(elements), "directives": directives})

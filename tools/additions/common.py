"""Shared helpers for the files with notebook additions."""
WIDGET_NOTE = ("Move the sliders and predict the change *before* you release the mouse. Without `ipywidgets` the cell runs once "
               "with the default values.")


def widget_block(func, **spec):
    """Source text of the `interact` call.

    A tuple (value, min, max, step) gives a slider (integer if all entries are integers);
    a list gives a dropdown whose default is its first entry; a dict {"options": [...], "value": v} sets the default.
    """
    rows = []
    for name, s in spec.items():
        if isinstance(s, tuple):
            kind = "IntSlider" if all(isinstance(v, int) for v in s) else "FloatSlider"
            v, lo, hi, st = s
            rows.append(f"{name}=widgets.{kind}(value={v}, min={lo}, max={hi}, step={st}, continuous_update=False)")
        else:
            opts, val = (s["options"], s["value"]) if isinstance(s, dict) else (s, s[0])
            rows.append(f"{name}=widgets.Dropdown(options={opts!r}, value={val!r})")
    pad = ",\n" + " " * 21
    return ("\ntry:\n    import ipywidgets as widgets\n"
            f"    widgets.interact({func}, " + pad.join(rows) + ")\n"
            "except ImportError:\n    print(\"ipywidgets not installed: static example.\")\n"
            f"    {func}()\n")

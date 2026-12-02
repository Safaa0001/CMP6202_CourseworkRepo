"""Execute the coursework notebook without Jupyter and store the outputs inside it.

    python run_notebook.py            # run all cells from the project root, save outputs
Plain `exec` of each code cell in one shared namespace; figures are captured as PNG outputs.
GenAI disclosure: i used Claude Sonnet 5.5 (Anthropic, 2026); to help me write this script, and to explain the code in the notebook. I did not use GenAI to write the notebook itself, or to generate any of the data or results - it was used as tool, not as a means to do the work form me.
"""
import base64, contextlib, io, json, sys, traceback
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks" / "coursework_classification.ipynb"

def main():
    nb = json.loads(NB.read_text()); ns = {"__name__": "__main__"}; n = 0
    import os; os.chdir(ROOT)
    for cell in nb["cells"]:
        if cell["cell_type"] != "code": continue
        n += 1; src = "".join(cell["source"]); buf = io.StringIO(); outs = []
        print(f"[cell {n}] running", flush=True)
        try:
            with contextlib.redirect_stdout(buf): exec(compile(src, f"cell{n}", "exec"), ns)
        except Exception:
            buf.write(traceback.format_exc()); print(traceback.format_exc(), flush=True)
        if buf.getvalue(): outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(keepends=True)})
        for num in plt.get_fignums():
            b = io.BytesIO(); plt.figure(num).savefig(b, format="png", dpi=100, bbox_inches="tight")
            outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
        plt.close("all"); cell["outputs"] = outs; cell["execution_count"] = n
    NB.write_text(json.dumps(nb, indent=1)); print("DONE", flush=True)

if __name__ == "__main__":
    main()
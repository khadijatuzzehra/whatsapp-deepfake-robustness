"""Step 6. Turn the result files into Markdown tables for the report."""
import pandas as pd

from common import folders, parser

TITLES = {"test": "Same generator as training (StyleGAN)", "cross": "Unseen generator (SDXL)", "whatsapp": "Real WhatsApp images"}


def table(df, cell):
    dets = list(dict.fromkeys(df.detector))
    lines = ["| condition | " + " | ".join(dets) + " |", "|---" * (len(dets) + 1) + "|"]
    for c in dict.fromkeys(df.condition):
        r = df[df.condition == c].set_index("detector")
        lines.append(f"| {c} | " + " | ".join(cell(r.loc[d]) for d in dets) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    _, out = folders(args.smoke)
    df = pd.concat([pd.read_csv(f) for f in (out / "results.csv", out / "whatsapp_results.csv") if f.exists()])
    text = []
    for s in dict.fromkeys(df.set):
        d = df[df.set == s]
        text += [f"## {TITLES[s]} (n = {d.n.iloc[0]})", "Accuracy % [95% interval]",
                 table(d, lambda r: f"{r.accuracy*100:.1f} [{r.acc_low*100:.1f}, {r.acc_high*100:.1f}]"),
                 "AUC", table(d, lambda r: f"{r.auc:.3f}"),
                 "Fakes caught % / real photos wrongly flagged %",
                 table(d, lambda r: f"{r.fakes_caught*100:.0f} / {r.reals_wrongly_flagged*100:.0f}")]
    (out / "tables.md").write_text("\n\n".join(text) + "\n")
    print(f"wrote {out/'tables.md'}")

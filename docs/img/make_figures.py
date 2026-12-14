"""Render the README figures (PNG, 2x) from the run receipt and the model configs.

Usage: python docs/img/make_figures.py   (needs matplotlib)

Run values come from docs/results/run9_receipt.json. Architecture values come from
gutenberg_experiment/models/transformer.py (TransformerConfig defaults) and from the
vendored nanochat GPT built by gutenberg_experiment/nanochat/model.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
RECEIPT = json.loads((HERE.parent / "results" / "run9_receipt.json").read_text())
DPI = 200  # 2x of a 100-dpi base

INK = "#1f2933"
MUTED = "#52606d"
C = {
    "data": ("#e4ecf7", "#5b7db1"),
    "proc": ("#eef2f6", "#7b8794"),
    "ngram": ("#e3f4e8", "#3d8b5a"),
    "trans": ("#fdebd3", "#c9792b"),
    "nano": ("#ece5f7", "#7a5bb0"),
    "gate": ("#fde4e1", "#c4483c"),
    "ok": ("#fff6d6", "#b8962e"),
}
plt.rcParams["font.family"] = "DejaVu Sans"


def canvas(w_in: float, h_in: float, w: float, h: float):
    fig = plt.figure(figsize=(w_in, h_in), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def box(ax, x, y, w, h, text, kind="proc", fs=8.5, bold_first=True, align="center"):
    face, edge = C[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.8",
            facecolor=face, edgecolor=edge, linewidth=1.4,
        )
    )
    lines = text.split("\n")
    n = len(lines)
    lh = fs * 0.19  # line height in data units for these canvases
    cy = y + h / 2
    tx = x + w / 2 if align == "center" else x + 1.2
    for i, line in enumerate(lines):
        yy = cy + (n - 1) * lh / 2 - i * lh
        ax.text(
            tx, yy, line, ha="center" if align == "center" else "left", va="center",
            fontsize=fs, color=INK, fontweight="bold" if (i == 0 and bold_first) else "normal",
        )


def arrow(ax, p1, p2, color=MUTED, style="-|>", rad=0.0, lw=1.4):
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                        connectionstyle=f"arc3,rad={rad}"),
    )


def title(ax, w, h, text, sub=None):
    ax.text(w / 2, h - 2.2, text, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    if sub:
        ax.text(w / 2, h - 4.6, sub, ha="center", va="center", fontsize=8.5, color=MUTED)


def save(fig, name):
    fig.savefig(HERE / name, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def fmt(n):
    return f"{n:,}"


R = RECEIPT
BPB = R["bits_per_byte"]
NC = R["nanochat"]
PB = R["pass_bar"]

# ---------------------------------------------------------------- 1. pipeline
def pipeline():
    W, H = 120, 92
    fig, ax = canvas(13, 13 * H / W, W, H)
    title(ax, W, H, "Experiment pipeline", "From book selection to the pass bar (single run, seed %d)" % R["seed"])

    y1, h1, w1 = 70, 14, 21
    xs = [2, 25.5, 49, 72.5, 96]
    fs1 = 8.4
    box(ax, xs[0], y1, w1, h1,
        "1. Book catalog\n30 public-domain books\n20 train / 5 validation / 5 test\nauthors disjoint across splits", "data", fs1)
    box(ax, xs[1], y1, w1, h1,
        "2. Download\nplain text from the\nProject Gutenberg cache URL\n(one primary edition per work)", "proc", fs1)
    box(ax, xs[2], y1, w1, h1,
        "3. Clean\nstrip Gutenberg header\nand footer boilerplate,\nnormalize blank lines", "proc", fs1)
    box(ax, xs[3], y1, w1, h1,
        "4. Freeze manifest\nsha256 of every cleaned book\ncharacters: 19,595,644 train\n2,352,758 val, 2,289,602 test", "data", fs1)
    box(ax, xs[4], y1, 22, h1,
        "5. Tokenize\nbyte-level BPE, vocab 8192\ntrained on train books only\ncontext length 256 tokens", "proc", fs1)
    for i in range(4):
        arrow(ax, (xs[i] + w1, y1 + h1 / 2), (xs[i + 1], y1 + h1 / 2))

    # arms, fed from a bus line below the tokenizer box
    ya, ha = 42, 19
    bus_y = 64.5
    ax.text(2, 67.2, "6. Train or fit each arm on the train split (validation split: tuning and checkpoint choice)",
            ha="left", va="center", fontsize=9, color=MUTED, fontstyle="italic")
    ax.plot([107, 107], [y1, bus_y], color=MUTED, lw=1.4, solid_capstyle="butt")
    ax.plot([21, 107], [bus_y, bus_y], color=MUTED, lw=1.4, solid_capstyle="butt")
    box(ax, 4, ya, 34, ha,
        "Smoothed n-gram\ncounts fit on train tokens\n(shared tokenizer)\norder tuned over 3 to 7 on validation\nselected order: %d" % R["ngram_order"],
        "ngram", 8.8)
    box(ax, 43, ya, 34, ha,
        "Transformer (shared tokenizer)\nAdamW, batch 16 x 256 tokens\nstops at the 5,000,000-token cap\nor after 60 min\nbest checkpoint by validation loss\nrun 9: %s tokens" % fmt(PB["training_tokens_processed"]),
        "trans", 8.8)
    box(ax, 82, ya, 34, ha,
        "nanochat GPT (own BPE, vocab 8192)\nbatch 4 x 256 tokens, same two caps\nbf16 on GPU\nrun 9: %s tokens" % fmt(NC["tokens_processed"]),
        "nano", 8.8)
    for x in (21, 60, 99):
        arrow(ax, (x, bus_y), (x, ya + ha + 0.2))

    ys, hs = 21, 14
    box(ax, 10, ys, 100, hs,
        "7. Score the 5 held-out test books\nnon-overlapping 256-token windows with identical next-token targets\n"
        "bits per byte = total nats / (ln 2 x bytes of the target tokens), all three arms\n"
        "pass-bar metric = mean nats per token, transformer vs n-gram (same tokenizer)",
        "data", 9.2)
    for x in (21, 60, 99):
        arrow(ax, (x, ya), (x, ys + hs + 0.2))

    yp, hp = 1.5, 15
    box(ax, 4, yp, 52, hp,
        "8. Pre-declared pass bar (docs/PASS_BAR.md)\nPass needs both:\n- transformer mean at least 5% lower than the n-gram mean\n- transformer lower on at least 4 of 5 test books",
        "gate", 8.8)
    box(ax, 64, yp, 52, hp,
        "9. Outcome\nPass: rerun with a second seed\nMiss: keep the negative result\nInconclusive: budget or integrity failure\nRun 9 result: Miss (transformer won 0 of 5 books)",
        "ok", 8.8)
    arrow(ax, (30, ys), (30, yp + hp + 0.2))
    arrow(ax, (56, yp + hp / 2), (64, yp + hp / 2))
    save(fig, "pipeline.png")


# ---------------------------------------------------------------- 2. GCP lifecycle
def gcp():
    W, H = 120, 89
    fig, ax = canvas(13, 13 * H / W, W, H)
    title(ax, W, H, "Cloud GPU run lifecycle", "One short-lived VM per run (run 9: %s, Python %s)" % (R["hardware"].replace("cuda:", ""), R["python_version"]))

    lanes = [
        (60, 20, "Launcher (operator machine)", "#f3f6fb"),
        (25, 32, "Compute Engine VM (single GPU)", "#fbf6ee"),
        (2, 21, "Results (private bucket and serial log)", "#f1f8f3"),
    ]
    for y, h, label, col in lanes:
        ax.add_patch(FancyBboxPatch((1, y), W - 2, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor=col, edgecolor="#d5dbe3", linewidth=1.0))
        ax.text(2.5, y + h - 1.8, label, fontsize=9.5, fontweight="bold", color=MUTED, va="center")

    fs = 8.0
    bw, bh, ly = 26, 14, 62
    box(ax, 4, ly, bw, bh, "1. Pack the commit\ngit archive of HEAD sent as\ninstance metadata\n(under 256 KiB)", "proc", fs)
    box(ax, 34, ly, bw, bh, "2. Private results bucket\ncreated if missing,\nuniform access, public\naccess prevention on", "proc", fs)
    box(ax, 64, ly, bw, bh, "3. Create the VM\nL4 GPU, 120-minute max run,\ntermination action DELETE,\nmaintenance policy TERMINATE", "gate", fs)
    box(ax, 94, ly, 22, bh, "Launcher tails the\nserial port output\nwhile the run goes", "proc", fs)
    for x in (4, 34):
        arrow(ax, (x + bw, ly + bh / 2), (x + 30, ly + bh / 2))

    vy1, vy2, vh, vw = 42, 28, 11, 26
    box(ax, 4, vy1, vw, vh, "4. Startup\nstop serial getty, wait for apt\nlock, install CUDA PyTorch,\nwait for nvidia-smi", "proc", fs)
    box(ax, 34, vy1, vw, vh, "5. CUDA preflight\nscore book 514 with untrained\nmodels; abort above 4 GiB\nper arm", "gate", fs)
    box(ax, 64, vy1, vw, vh, "6. Hard gate\nupload receipt, read it back;\nfailure aborts before training", "gate", fs)
    box(ax, 94, vy1, 22, vh, "7. Transformer\ntrain, then upload\nmilestone", "trans", fs)
    box(ax, 94, vy2, 22, vh, "8. n-gram fit, then\nnanochat train;\nupload after each", "ngram", fs)
    box(ax, 64, vy2, vw, vh, "9. Test scoring\nbits per byte on 5 books,\nfinal run_receipt.json", "data", fs)
    box(ax, 34, vy2, vw, vh, "10. Exit trap\nprint results block to serial,\nupload to bucket, hold for\nRESULTS_HOLD_SECONDS", "proc", fs)
    box(ax, 4, vy2, vw, vh, "11. VM deletes itself\n(the 120-minute cap deletes\nit if self-delete fails)", "gate", fs)
    arrow(ax, (30, vy1 + vh / 2), (34, vy1 + vh / 2))
    arrow(ax, (60, vy1 + vh / 2), (64, vy1 + vh / 2))
    arrow(ax, (90, vy1 + vh / 2), (94, vy1 + vh / 2))
    arrow(ax, (105, vy1), (105, vy2 + vh))
    arrow(ax, (94, vy2 + vh / 2), (90, vy2 + vh / 2))
    arrow(ax, (64, vy2 + vh / 2), (60, vy2 + vh / 2))
    arrow(ax, (34, vy2 + vh / 2), (30, vy2 + vh / 2))
    arrow(ax, (77, ly), (24, vy1 + vh + 0.2), color=C["gate"][1])
    ax.text(50, 57.6, "VM boots and runs the startup script", fontsize=7.5, color=C["gate"][1], va="center", ha="center",
            bbox=dict(facecolor="#fbf6ee", edgecolor="none", pad=1.0))

    ry, rh = 4, 13
    box(ax, 4, ry, 34, rh, "Bucket prefix (private)\nreceipt after preflight, after each arm\nand from the exit trap; final files:\nreceipt, manifest, tokenizer,\nstartup log, results tar", "ngram", 7.6)
    box(ax, 44, ry, 34, rh, "Serial log\nresults block (base64 tar.gz) between\nRESULTS_B64_BEGIN and END,\ncaptured while the VM holds", "ngram", 7.6)
    box(ax, 84, ry, 32, rh, "Extraction by the operator\nscripts/extract_gcp_results.sh (serial)\nscripts/fetch_results.sh (bucket)", "proc", 7.6)
    arrow(ax, (47, vy2), (21, ry + rh + 0.2), color=C["ngram"][1])
    arrow(ax, (47, vy2), (61, ry + rh + 0.2), color=C["ngram"][1])
    arrow(ax, (78, ry + rh / 2 + 3), (84, ry + rh / 2 + 3))
    save(fig, "gcp_lifecycle.png")


# ---------------------------------------------------------------- 3. n-gram
def ngram():
    W, H = 100, 78
    fig, ax = canvas(10, 10 * H / W, W, H)
    title(ax, W, H, "Smoothed n-gram (order 3)", "Counts over tokenizer ids; no learned weights")
    box(ax, 28, 62, 44, 8, "Context: previous 2 token ids\n(BPE vocab 8192)", "data", 9.5)
    bw = 25
    xs = [4, 37.5, 71]
    box(ax, xs[0], 40, bw, 15, "Order-3 table\nhistory of 2 ids\n-> counts of the next id", "ngram", 9)
    box(ax, xs[1], 40, bw, 15, "Order-2 table\nhistory of 1 id\n-> counts of the next id", "ngram", 9)
    box(ax, xs[2], 40, bw, 15, "Order-1 base\nempty history\n-> continuation unigram", "ngram", 9)
    for x in xs:
        arrow(ax, (50, 62), (x + bw / 2, 55.2))
    for i in range(2):
        arrow(ax, (xs[i] + bw, 47.5), (xs[i + 1], 47.5), color=C["ngram"][1])
        ax.text(xs[i] + bw + 4.25, 50.0, "back off", ha="center", fontsize=7.5, color=MUTED)
    box(ax, 8, 21, 84, 14,
        "Interpolated absolute discounting\nP(w | h) = max(c(h,w) - 0.75, 0) / c(h)  +  lambda(h) x P(w | shorter h)\n"
        "lambda(h) = 0.75 x (distinct next ids seen after h) / c(h)\n"
        "base case: continuation count of w / total continuation count", "proc", 9)
    for x in xs:
        arrow(ax, (x + bw / 2, 40), (min(max(x + bw / 2, 25), 75), 35.2))
    box(ax, 8, 3, 84, 13,
        "Setup in this experiment\nOrders 3 to 7 fit once on the train split; order picked on validation: selected %d\n"
        "Discount 0.75. Probability floor 1e-20 before the log.\n"
        "Table size is not recorded in the run receipt. Peak memory during fit and tune: %s MiB" % (R["ngram_order"], f"{R['stage_peak_rss_mib']['ngram_fit']:,.1f}"),
        "data", 8.8)
    arrow(ax, (50, 21), (50, 16.2))
    save(fig, "arch_ngram.png")


# ---------------------------------------------------------------- 4. transformer
def transformer():
    W, H = 100, 112
    fig, ax = canvas(10, 10 * H / W, W, H)
    title(ax, W, H, "Transformer (shared BPE tokenizer)", "Pre-norm decoder, tied input/output embedding: ~5.3M parameters (5,322,240)")
    cx, bw = 8, 52
    box(ax, cx, 98, bw, 7, "Token ids (up to 256)", "data", 10, bold_first=False)
    box(ax, cx, 84, bw, 10, "Embeddings\ntoken 8192 x 256 (2,097,152)\n+ learned position 256 x 256 (65,536)", "trans", 9.5)
    arrow(ax, (cx + bw / 2, 98), (cx + bw / 2, 94.2))
    # block
    ax.add_patch(FancyBboxPatch((cx - 2, 36), bw + 4, 44, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#fffaf2", edgecolor=C["trans"][1], linewidth=1.4, linestyle="--"))
    ax.text(cx + bw / 2, 77.5, "Decoder block, repeated 4 times (3,159,040 parameters in total)", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    arrow(ax, (cx + bw / 2, 84), (cx + bw / 2, 80.2))
    box(ax, cx + 2, 62, bw - 4, 12, "LayerNorm, then causal self-attention\n4 heads of 64 dimensions\nresidual add, dropout 0.1", "trans", 9.5)
    box(ax, cx + 2, 44, bw - 4, 13, "LayerNorm, then feed-forward\n256 -> 1024 -> 256, GELU\nresidual add, dropout 0.1", "trans", 9.5)
    arrow(ax, (cx + bw / 2, 62), (cx + bw / 2, 57.2))
    arrow(ax, (cx + bw / 2, 36), (cx + bw / 2, 32.2))
    box(ax, cx, 24, bw, 8, "Final LayerNorm (512)", "trans", 10, bold_first=False)
    arrow(ax, (cx + bw / 2, 24), (cx + bw / 2, 20.2))
    box(ax, cx, 10, bw, 10, "Output projection (weights tied with\nthe token embedding, no extra parameters)\nlogits over 8192 tokens", "trans", 9.5)
    # stats panel
    box(ax, 66, 36, 31, 62,
        "Configuration\n\nvocab size 8192\nmodel width 256\nlayers 4\nheads 4\nfeed-forward 1024\ncontext 256\ndropout 0.1\n\nParameters\n\ntotal 5,322,240\ntoken embedding 2,097,152\nposition embedding 65,536\nblocks 3,159,040\nfinal LayerNorm 512\n\nnon-embedding\n3,159,552 (blocks +\nfinal LayerNorm)",
        "proc", 9.2)
    save(fig, "arch_transformer.png")


# ---------------------------------------------------------------- 5. nanochat
def nanochat():
    W, H = 100, 118
    fig, ax = canvas(10, 10 * H / W, W, H)
    title(ax, W, H, "nanochat GPT (own BPE tokenizer)", "Vendored subset, depth 4: ~11.5M parameters (%s)" % fmt(NC["param_total"]))
    cx, bw = 8, 52
    box(ax, cx, 104, bw, 7, "Token ids (up to 256)", "data", 10, bold_first=False)
    box(ax, cx, 90, bw, 10, "Token embedding 8192 x 256 (2,097,152)\nRMS norm; no learned positions\n(rotary position encoding inside attention)", "nano", 9.2)
    arrow(ax, (cx + bw / 2, 104), (cx + bw / 2, 100.2))
    ax.add_patch(FancyBboxPatch((cx - 2, 38), bw + 4, 48, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor="#faf7fd", edgecolor=C["nano"][1], linewidth=1.4, linestyle="--"))
    ax.text(cx + bw / 2, 83.5, "Block, repeated 4 times (3,145,776 parameters)", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    arrow(ax, (cx + bw / 2, 90), (cx + bw / 2, 86.2))
    box(ax, cx + 2, 64, bw - 4, 16, "RMS norm, then causal self-attention\n2 heads of 128 dimensions, rotary\nfull-context window (pattern L)\nlayers 1 and 3 add a value embedding\n(8192 x 256 each), gated", "nano", 9.2)
    box(ax, cx + 2, 44, bw - 4, 13, "RMS norm, then MLP\n256 -> 1024 -> 256, ReLU squared\nper-layer residual scaling", "nano", 9.2)
    arrow(ax, (cx + bw / 2, 64), (cx + bw / 2, 57.2))
    arrow(ax, (cx + bw / 2, 38), (cx + bw / 2, 34.2))
    box(ax, cx, 24, bw, 10, "RMS norm\nlogit soft cap at 15", "nano", 9.8)
    arrow(ax, (cx + bw / 2, 24), (cx + bw / 2, 20.2))
    box(ax, cx, 10, bw, 10, "Output head 8192 x 256 (2,097,152)\nnot tied to the token embedding\nlogits over 8192 tokens", "nano", 9.2)
    box(ax, 66, 38, 31, 66,
        "Configuration\n\ndepth 4\nmodel width 256\nheads 2 (128 dim)\nvocab size 8192\ncontext 256\nwindow pattern L\ncompute dtype bf16\nupstream pin 92d63d4\n\nParameters\n\ntotal 11,534,418\ntoken embedding 2,097,152\nvalue embeddings 4,194,304\noutput head 2,097,152\nblocks 3,145,776\nscalars 34\n\nnon-embedding\n(as defined in code:\nblocks + head + scalars)\n5,242,962",
        "proc", 9.2)
    save(fig, "arch_nanochat.png")


# ---------------------------------------------------------------- 6. results table
def results():
    per = {b["gutenberg_id"]: b for b in R["per_book"]}
    order = [6133, 2852, 16389, 514, 35]
    arms = [("n-gram", "ngram"), ("transformer", "transformer"), ("nanochat", "nanochat")]
    rows = [("Book %d" % i, [per[i][k + "_bpb"] for _, k in arms]) for i in order]
    rows.append(("Test mean (5 books)", [BPB["test_mean"][k] for _, k in arms]))
    rows.append(("Validation (first validation book only)", [BPB["validation"][k] for _, k in arms]))
    W, H = 100, 62
    fig, ax = canvas(10, 10 * H / W, W, H)
    title(ax, W, H, "Test results: bits per byte (lower is better)", "GPU run 9, seed %d, %d test books; best value per row is highlighted" % (R["seed"], len(order)))
    x0 = [3, 40, 60, 80]
    colw = [37, 20, 20, 17]
    y = 49
    rh = 4.6
    heads = ["Book (Gutenberg id)"] + [a for a, _ in arms]
    for j, t in enumerate(heads):
        ax.add_patch(FancyBboxPatch((x0[j], y), colw[j], rh, boxstyle="square,pad=0", facecolor="#dfe7f1", edgecolor="#b8c4d3"))
        ax.text(x0[j] + colw[j] / 2, y + rh / 2, t, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    for i, (label, vals) in enumerate(rows):
        yy = y - (i + 1) * rh - (1.2 if i >= 5 else 0)
        best = min(vals)
        is_mean = i >= 5
        for j in range(4):
            face = "#f1f4f8" if is_mean else "white"
            v = None if j == 0 else vals[j - 1]
            if v is not None and v == best:
                face = "#e3f4e8"
            ax.add_patch(FancyBboxPatch((x0[j], yy), colw[j], rh, boxstyle="square,pad=0", facecolor=face, edgecolor="#d5dbe3"))
            txt = label if j == 0 else f"{v:.4f}"
            ax.text(x0[j] + (1.2 if j == 0 else colw[j] / 2), yy + rh / 2, txt, ha="left" if j == 0 else "center",
                    va="center", fontsize=9, color=INK, fontweight="bold" if (is_mean or (v is not None and v == best)) else "normal")
    yy = 6
    rel = PB["relative_improvement"]
    box(ax, 3, 2.2, 94, 11,
        "Pass bar (nats per token, n-gram vs transformer): n-gram mean %.4f, transformer mean %.4f, relative improvement %+.4f\n"
        "Transformer won %d of %d test books. Outcome: %s. The n-gram has the lowest score on every book."
        % (PB["ngram_mean_nats"], PB["transformer_mean_nats"], rel, PB["transformer_book_wins"], len(order), PB["outcome"]),
        "ok", 9.0, bold_first=False)
    save(fig, "results_table.png")


if __name__ == "__main__":
    pipeline()
    gcp()
    ngram()
    transformer()
    nanochat()
    results()
    print("figures written to", HERE)

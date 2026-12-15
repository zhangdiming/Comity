import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
R = next(d for d in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "code", "results"),
                     os.path.join(HERE, "..", "..", "..", "..", "code", "results")) if os.path.isdir(d))
J = json.load(open(f"{R}/missweight_exploratory.json"))
TL = [("main", "Main"), ("heldout", "Held-out"), ("heavy", "Heavier"), ("duty", "Duty-cycled"),
      ("fd_heldout", "Design-time, held-out"), ("fd_heavy", "Design-time, heavier"), ("fd_duty", "Design-time, duty-cycled"),
      ("yield1", "Yield timeline 1"), ("yield2", "Yield timeline 2"), ("yield3", "Yield timeline 3"),
      ("yield4", "Yield timeline 4"), ("yield5", "Yield timeline 5"), ("yield5_yielding", "Yield timeline 5$^{a}$")]
LABEL = {"edgeadart": "kind-blind", "edgeadart-typed": "kind-aware", "edgeadart-typed-pf": "kind-aware-pf",
         "edgeadart-greedy": "greedy"}


def name(rt):
    return "\\emph{fixed-design}" if rt == "fixed-design" else f"\\textsf{{{LABEL.get(rt, rt)}}}"


print(r"""\begin{table}[tp]
\caption{The service's miss rate (\%) under three weightings, per timeline and runtime (exploratory). Phases: the mean of
the phases' miss rates, as reported for the controller's timelines. Run: the share of each run's requests, as reported for
the design-time comparison and the yield timelines. All: the share of all requests of all runs.}
\label{tab:missweight}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrr}
\toprule
Timeline & Runtime & Phases & Run & All\\
\midrule""")
for i, (k, title) in enumerate(TL):
    rows = sorted(J[k]["runtimes"].items(), key=lambda kv: kv[1]["phase"])
    if i: print("\\addlinespace")
    for j, (rt, x) in enumerate(rows):
        print(f"{title if j == 0 else ''} & {name(rt)} & {x['phase']:.2f} & {x['run']:.2f} & {x['pooled']:.2f}\\\\")
print(r"""\bottomrule
\end{tabular}
\vspace{2pt}

\raggedright\footnotesize $^{a}$The seven models that yield, whose runs the plan's criterion counts.
\end{table}""")

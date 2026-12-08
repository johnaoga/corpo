"""Write every table of the paper (and the numbers quoted in the text) as CSV, plus one Markdown file with all of
them, from the analysis tables in report/data/ (seconds, no solver needed).

  python report/make_tables.py [--data report/data] [--out report/out/tables]
"""
import argparse
import os


import paper


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=paper.DATA)
    ap.add_argument("--out", default=os.path.join(paper.HERE, "out", "tables"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = paper.Data(a.data)
    tables = dict(paper.TABLES)
    top, bottom = paper.table10_solving(d)
    md = ["# Tables of the paper, regenerated from report/data\n"]
    for name in sorted(list(tables) + ["table10_solving_minizinc", "table10_solving_cpsat"]):
        if name == "table10_solving_minizinc":
            df = top
        elif name == "table10_solving_cpsat":
            df = bottom
        else:
            df = tables[name](d)
        df.to_csv(os.path.join(a.out, name + ".csv"), index=False)
        md += [f"## {name}\n", df.to_markdown(index=False, floatfmt=".4g"), ""]
        print(f"{name:40s} {len(df):4d} rows")
    with open(os.path.join(a.out, "ALL_TABLES.md"), "w") as fh:
        fh.write("\n".join(md))
    print("->", a.out)


if __name__ == "__main__":
    main()

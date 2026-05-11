#!/usr/bin/env python3
import csv
import os
import html

CSV_FILES = ["performance_log.csv", "prediction_log.csv"]


def csv_to_xls(csv_path, xls_path):
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        rows = list(reader)
    with open(xls_path, 'w', encoding='utf-8') as f:
        f.write('<html><head><meta charset="utf-8"></head><body><table border="1">')
        for row in rows:
            f.write('<tr>')
            for cell in row:
                f.write('<td>{}</td>'.format(html.escape(cell)))
            f.write('</tr>')
        f.write('</table></body></html>')


if __name__ == '__main__':
    cwd = os.getcwd()
    created = []
    for name in CSV_FILES:
        csv_path = os.path.join(cwd, name)
        if not os.path.exists(csv_path):
            print(f"Skipping missing file: {name}")
            continue
        base, _ = os.path.splitext(name)
        xls_name = base + '.xls'
        xls_path = os.path.join(cwd, xls_name)
        csv_to_xls(csv_path, xls_path)
        created.append(xls_name)
        print(f"Created: {xls_name}")
    if not created:
        print("No files created.")
    else:
        print("Done.")

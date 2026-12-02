# -*- coding: utf-8 -*-
"""
Submit the weekly portal reports (added 2026-11-30)
===================================================
Agmarknet's data API needs a captcha (README, "Captcha block"), so a person downloads one "Daily Price Arrival Report"
per crop. This script does everything after that download. It never contacts the portal.

  1. finds the newest combined report for tomato, onion and potato in the Downloads folder (by header and Commodity
     column, whatever the file is called);
  2. checks each one: complete Monday-Sunday weeks only, no older than 14 days, potato holding West Bengal and
     Uttarakhand; and, where the local trusted file exists, converts it and runs the same validate_scrape.py gate as
     the cloud job (nothing local is modified);
  3. with --upload, copies the reports that passed to TOP_Digital_Twin_Raw_Data/portal_reports/<crop>/ on Drive;
  4. with --run, starts the weekly refresh workflow (only if all three crops were uploaded, unless --allow-partial).

Usage
  python scripts/weekly_refresh/submit_reports.py                  # check only
  python scripts/weekly_refresh/submit_reports.py --upload --run   # check, upload, start the refresh

Needs: pandas; for --upload an rclone remote "gdrive" that works on this computer; for --run the GitHub CLI, logged in.
"""
import argparse
import datetime as dt
import glob
import os
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import portal_reports  # noqa: E402

CROPS = ['tomato', 'onion', 'potato']
REMOTE = 'gdrive:TOP_Digital_Twin_Raw_Data/portal_reports'
MAX_AGE_DAYS = 14                      # the same staleness tolerance as validate_scrape.py
POTATO_STATES = {'west bengal', 'uttarakhand'}


def find_downloads(folder, within_days):
    """{crop: (path, DataFrame)} -- for each crop the report that reaches the latest date (ties: newest file)."""
    best = {}
    limit = dt.datetime.now().timestamp() - within_days * 86400
    for path in glob.glob(os.path.join(folder, '*.csv')):
        if os.path.getmtime(path) < limit or not portal_reports._looks_like_combined_report(path):
            continue
        try:
            d = portal_reports._read_report(path)
            names = d['Commodity'].astype(str).str.strip().str.lower()
            d['_date'] = pd.to_datetime(d['Arrival Date'], format='%d-%m-%Y', errors='coerce')
        except (KeyError, ValueError, OSError) as exc:
            print(f'  could not read {os.path.basename(path)}: {exc}')
            continue
        for crop in CROPS:
            part = d[(names == crop) & d['_date'].notna()]
            if part.empty:
                continue
            key = (part['_date'].max(), os.path.getmtime(path))
            if crop not in best or key > best[crop][0]:
                best[crop] = (key, path, part)
    return {c: (v[1], v[2]) for c, v in best.items()}


def check(crop, path, d, downloads):
    """Returns a list of problems; prints the summary."""
    problems = []
    last = d['_date'].max()
    complete = last if last.weekday() == 6 else last - pd.Timedelta(days=last.weekday() + 1)
    age = (pd.Timestamp(dt.date.today()) - complete).days
    states = set(d['State/UT'].astype(str).str.strip().str.lower())
    print(f'\n{crop.upper()}: {os.path.basename(path)}')
    print(f'  {len(d):,} rows, {d["_date"].min().date()} to {last.date()}; last complete week ends {complete.date()} ({age} days ago); {len(states)} states')
    if complete < d['_date'].min():
        problems.append('the report holds no complete Monday-Sunday week')
    if age > MAX_AGE_DAYS:
        problems.append(f'too old: the last complete week ended {age} days ago (limit {MAX_AGE_DAYS}); download a newer report')
    if crop == 'potato' and not POTATO_STATES <= states:
        problems.append(f'potato report lacks {sorted(POTATO_STATES - states)}')
    trusted = os.path.join(downloads, f'{crop}_all_india_apmcs_2000_2026.csv')
    if problems or not os.path.exists(trusted):
        if not problems:
            print('  no local trusted file: the full validation runs only in the cloud job')
        return problems
    print('  validating against the local trusted file (this copy may be older than the one on Drive) ...')
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, f'{crop}_weekly_scrape.csv')
        try:
            portal_reports.build_scrape(crop, path, None, trusted, out, log=lambda m: print('  ' + m.strip()))
        except SystemExit as exc:
            return [f'conversion failed: {exc}']
        r = subprocess.run([sys.executable, os.path.join(HERE, 'validate_scrape.py'), crop, trusted, out],
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        for line in r.stdout.splitlines():
            if 'FAIL' in line or 'WARN' in line:
                print('  ' + line.strip())
        if r.returncode:
            problems.append('validate_scrape.py failed (lines above)')
    return problems


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    ap = argparse.ArgumentParser(description='Check, upload and submit the weekly portal reports.')
    ap.add_argument('--folder', default=os.path.join(os.path.expanduser('~'), 'Downloads'))
    ap.add_argument('--within-days', type=int, default=10, help='only look at files saved in the last N days')
    ap.add_argument('--upload', action='store_true', help='copy the reports that pass to Drive')
    ap.add_argument('--run', action='store_true', help='start the weekly refresh workflow after uploading')
    ap.add_argument('--allow-partial', action='store_true', help='start the workflow even if a crop is missing')
    a = ap.parse_args()
    if a.run and not a.upload:
        ap.error('--run needs --upload')

    found = find_downloads(a.folder, a.within_days)
    good = {}
    for crop in CROPS:
        if crop not in found:
            print(f'\n{crop.upper()}: no report found in {a.folder} from the last {a.within_days} days')
            continue
        path, d = found[crop]
        problems = check(crop, path, d, a.folder)
        for p in problems:
            print(f'  PROBLEM: {p}')
        if not problems:
            print('  OK')
            good[crop] = (path, d)

    missing = [c for c in CROPS if c not in good]
    print('\nReady: ' + (', '.join(good) or 'none') + ('   Missing or failing: ' + ', '.join(missing) if missing else ''))
    if not a.upload:
        print('Check only. Add --upload --run to send the reports and start the refresh.')
        return 0 if not missing else 1

    uploaded = []
    for crop, (path, d) in good.items():
        name = f'Daily Price Arrival Report {crop} {d["_date"].min():%Y-%m-%d} to {d["_date"].max():%Y-%m-%d}.csv'
        code, out = run(['rclone', 'copyto', path, f'{REMOTE}/{crop}/{name}'])
        if code:
            print(f'\nUPLOAD FAILED for {crop}:\n{out[-600:]}')
            low = out.lower()
            web = 'or upload the files in the Drive web page to TOP_Digital_Twin_Raw_Data/portal_reports/<crop>/'
            if 'invalid_client' in low:     # checked first: this output can also mention "token"
                print('\nGoogle rejects the client ID or secret saved in the "gdrive" remote, so reconnecting alone is unlikely to help.\n'
                      'Fix it yourself: run "rclone config", edit "gdrive", enter a valid client_id and client_secret (or leave both\n'
                      "empty to use rclone's built-in client) and authorise again,\n" + web)
            elif 'token' in low or 'invalid_grant' in low:
                print('\nThe Drive sign-in on this computer is not working. Renew it yourself with:\n  rclone config reconnect gdrive:\n' + web)
            return 2
        print(f'uploaded {crop}: {name}')
        uploaded.append(crop)

    if a.run:
        if len(uploaded) < len(CROPS) and not a.allow_partial:
            print('Refresh NOT started: not all three crops were uploaded (use --allow-partial to start anyway).')
            return 1
        code, out = run(['gh', 'workflow', 'run', 'weekly_refresh.yml', '--ref', 'master'])
        print(out if code else 'Weekly refresh started. When it finishes (about 2 hours) review and merge its pull request.')
        return 2 if code else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())

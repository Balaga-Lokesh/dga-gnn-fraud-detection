"""Lock the laptop once the experiments have finished.

    python scripts/lock_when_done.py            # run in a SECOND terminal while training runs
    python scripts/lock_when_done.py --check    # just show what it sees right now, don't wait

How it decides "finished": every 20 s it looks for running training processes
(python ... train.py / baselines.py) and for the cool-down pause (timeout.exe) that
finish_part_a.bat inserts between runs. When none of them has been seen for
--idle minutes in a row (default 3, longer than the 90 s cool-down), it locks
the screen with the normal Windows lock (same as pressing Win+L). Nothing is
closed or shut down; press Ctrl+C here to cancel.
Uses only the Python standard library, so it works with or without the venv.
"""
import argparse
import ctypes
import subprocess
import time

WATCH = ('train.py', 'baselines.py')


def busy_processes():
    """Return short descriptions of running training / cool-down processes."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='timeout.exe'\" | "
          "ForEach-Object { $_.Name + '|' + $_.CommandLine }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', ps],
                         capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        name, _, cmd = line.partition('|')
        if name.lower() == 'timeout.exe':
            found.append('cool-down pause')
        elif any(w in cmd for w in WATCH):
            found.append(cmd.split('--tag')[-1].strip() if '--tag' in cmd else cmd.strip()[-60:])
    return sorted(set(found))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--idle', type=float, default=3, help='minutes with nothing running before locking')
    ap.add_argument('--poll', type=int, default=20, help='seconds between checks')
    ap.add_argument('--check', action='store_true', help='print what is running now and exit')
    args = ap.parse_args()

    if args.check:
        print('running:', busy_processes() or 'nothing')
        return

    print(f'Watching for training to finish; will lock after {args.idle:g} idle minutes. Ctrl+C to cancel.')
    seen_busy, idle_since = False, None
    while True:
        running = busy_processes()
        now = time.strftime('%H:%M:%S')
        if running:
            seen_busy, idle_since = True, None
            print(f'[{now}] running: {", ".join(running)}')
        elif seen_busy:
            idle_since = idle_since or time.time()
            idle_min = (time.time() - idle_since) / 60
            print(f'[{now}] nothing running for {idle_min:.1f} min')
            if idle_min >= args.idle:
                print(f'[{now}] experiments finished -> locking the laptop')
                ctypes.windll.user32.LockWorkStation()
                return
        else:
            print(f'[{now}] no training running yet; waiting for it to start')
        time.sleep(args.poll)


if __name__ == '__main__':
    main()

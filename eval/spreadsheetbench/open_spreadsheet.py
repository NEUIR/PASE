#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

_SUPPORTED_EXT = {".xlsx", ".xls"}


def find_soffice() -> str | None:
    """Find LibreOffice in the active environment, on PATH, or on macOS."""
    for prefix in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if prefix:
            bin_dir = os.path.join(prefix, "bin")
            for name in ("soffice", "libreoffice"):
                if path := shutil.which(name, path=bin_dir):
                    return path

    for name in ("soffice", "libreoffice",
                 "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if path := shutil.which(name):
            return path
    return None


# ── win32com backend (Windows only; kept for cross-platform parity) ─────────

def just_open_win32com(filename: str) -> bool:
    """Open+save a spreadsheet via Excel COM automation (Windows only)."""
    from win32com.client import Dispatch  # type: ignore

    filename = os.path.abspath(filename)
    xl_app = Dispatch("Excel.Application")
    xl_app.Visible = False
    xl_app.DisplayAlerts = False
    xl_app.ScreenUpdating = False
    try:
        xl_book = xl_app.Workbooks.Open(Filename=filename, UpdateLinks=False, ReadOnly=False)
        xl_book.Save()
        xl_book.Close(SaveChanges=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"win32com error: {e}")
        return False
    finally:
        xl_app.Quit()


# ── libreoffice convert-to backend ───────────────────────────────────────────

# Per-worker state, populated by _worker_init in each subprocess.
_W_SOFFICE: str | None = None
_W_PROFILE: str | None = None


def _file_uri(path: str) -> str:
    """Convert an absolute path to a file:// URL for -env:UserInstallation."""
    return Path(path).absolute().as_uri()


def _worker_init(soffice_path: str, profile_root: str) -> None:
    """ProcessPoolExecutor initializer: build + prewarm an isolated profile."""
    global _W_SOFFICE, _W_PROFILE
    _W_SOFFICE = soffice_path
    _W_PROFILE = tempfile.mkdtemp(prefix=f"lo_worker_{os.getpid()}_", dir=profile_root)
    # Prewarm: launch soffice once to materialize the profile dir so the
    # first real convert-to call doesn't pay the cold-start init cost.
    try:
        subprocess.run(
            [soffice_path, f"-env:UserInstallation={_file_uri(_W_PROFILE)}",
             "--headless", "--norestore", "--terminate_after_init"],
            capture_output=True, text=True, timeout=90,
        )
    except Exception:
        pass  # prewarm is best-effort; real call will surface real errors


def just_open_libreoffice(filename: str, soffice_path: str,
                          profile_dir: str | None = None,
                          timeout: int = 120) -> bool:
    """Recalc one file via soffice --convert-to, in place.

    LibreOffice loads the file (recalcing formulas and caching computed
    values), writes it as xlsx to a temp dir, then we move it back over the
    original. An isolated ``UserInstallation`` profile avoids lock contention
    across concurrent workers.
    """
    filename = os.path.abspath(filename)
    if not os.path.isfile(filename):
        print(f"File not found: {filename}")
        return False

    original_dir = os.path.dirname(filename)
    basename = os.path.basename(filename)
    name, ext = os.path.splitext(basename)

    env_args = []
    if profile_dir:
        env_args = [f"-env:UserInstallation={_file_uri(profile_dir)}"]

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [soffice_path, *env_args,
               "--headless", "--calc",
               "--convert-to", "xlsx:Calc MS Excel 2007 XML",
               "--outdir", tmpdir,
               filename]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            print(f"Timeout processing: {basename}")
            return False
        except Exception as e:  # noqa: BLE001
            print(f"Error processing {basename}: {e}")
            return False

        if result.returncode != 0:
            print(f"LibreOffice error for {basename}: {result.stderr.strip()}")
            return False

        converted = os.path.join(tmpdir, name + ".xlsx")
        if not os.path.isfile(converted):
            print(f"Converted file not found for {basename}")
            return False

        dest = os.path.join(original_dir, name + ".xlsx")
        # Overwrite the original with the recalced copy.
        shutil.move(converted, dest)

        # If the original was .xls (not .xlsx), remove the stale old file.
        if ext.lower() == ".xls" and os.path.abspath(filename) != os.path.abspath(dest):
            try:
                os.remove(filename)
            except OSError:
                pass
        return True


def _worker_convert(full_path: str) -> tuple[str, bool]:
    """ProcessPoolExecutor task: recalc one file using this worker's profile."""
    ok = just_open_libreoffice(full_path, soffice_path=_W_SOFFICE,
                               profile_dir=_W_PROFILE)
    return full_path, ok


def _purge_stale_locks(dir_path: str) -> None:
    """Remove .~lock.<name># files left by killed soffice runs (they hang later runs)."""
    stale = [f for f in os.listdir(dir_path)
             if f.startswith(".~lock.") and f.endswith("#")]
    if stale:
        print(f"Removing {len(stale)} stale LibreOffice lock file(s)")
        for lf in stale:
            try:
                os.remove(os.path.join(dir_path, lf))
            except OSError:
                pass


def open_all_spreadsheet_in_dir(dir_path: str, backend: str,
                                soffice_path: str | None = None,
                                jobs: int = 8) -> None:
    """Recalc every spreadsheet in ``dir_path`` in place."""
    if not os.path.isdir(dir_path):
        print(f"Not a valid dir path: {dir_path}")
        return

    files = sorted(f for f in os.listdir(dir_path)
                   if os.path.splitext(f)[1].lower() in _SUPPORTED_EXT)
    if not files:
        print(f"No spreadsheet files found in {dir_path}")
        return

    _purge_stale_locks(dir_path)

    # win32com is single-instance per session; don't parallelize it.
    if backend != "libreoffice":
        jobs = 1

    jobs = max(1, int(jobs))
    print(f"Found {len(files)} spreadsheet(s); using {backend} backend with {jobs} worker(s)")

    success = failed = 0
    failed_files: list[str] = []

    # Serial path (jobs==1 or non-libreoffice backend).
    if jobs == 1 or backend != "libreoffice":
        shared_profile = None
        try:
            if backend == "libreoffice":
                soff = soffice_path or find_soffice()
                if not soff:
                    print("ERROR: LibreOffice not found. Pass --soffice /path/to/soffice.")
                    return
                shared_profile = tempfile.mkdtemp(prefix="lo_serial_")
                # prewarm shared profile
                try:
                    subprocess.run(
                        [soff, f"-env:UserInstallation={_file_uri(shared_profile)}",
                         "--headless", "--norestore", "--terminate_after_init"],
                        capture_output=True, text=True, timeout=90,
                    )
                except Exception:
                    pass
            for filename in tqdm(files, desc="recalc", unit="file"):
                full_path = os.path.join(dir_path, filename)
                if backend == "libreoffice":
                    ok = just_open_libreoffice(full_path, soffice_path=soff,
                                               profile_dir=shared_profile)
                else:
                    ok = just_open_win32com(full_path)
                if ok:
                    success += 1
                else:
                    failed += 1
                    failed_files.append(filename)
        finally:
            if shared_profile:
                shutil.rmtree(shared_profile, ignore_errors=True)
    else:
        # Parallel path: N isolated profiles via ProcessPoolExecutor.
        soff = soffice_path or find_soffice()
        if not soff:
            print("ERROR: LibreOffice not found. Pass --soffice /path/to/soffice.")
            return
        profile_root = tempfile.mkdtemp(prefix="lo_profiles_")
        try:
            with ProcessPoolExecutor(
                max_workers=jobs,
                initializer=_worker_init,
                initargs=(soff, profile_root),
            ) as ex:
                futures = [ex.submit(_worker_convert, os.path.join(dir_path, f))
                           for f in files]
                for fut in tqdm(as_completed(futures), total=len(futures),
                                desc="recalc", unit="file"):
                    _path, ok = fut.result()
                    if ok:
                        success += 1
                    else:
                        failed += 1
                        failed_files.append(os.path.basename(_path))
        finally:
            shutil.rmtree(profile_root, ignore_errors=True)

    print(f"\nDone. {success} succeeded, {failed} failed out of {len(files)} files.")
    if failed_files:
        print(f"Failed files: {failed_files}")


def detect_backend() -> str | None:
    """Auto-detect the best available backend."""
    if platform.system() == "Windows":
        try:
            import win32com.client  # noqa: F401
            return "win32com"
        except ImportError:
            pass
    if find_soffice():
        return "libreoffice"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-recalculate spreadsheets to cache formula values."
    )
    parser.add_argument("--dir_path", type=str, required=True,
                        help="Directory containing spreadsheet files")
    parser.add_argument("--backend", type=str, choices=["libreoffice", "win32com"],
                        default=None,
                        help="Recalculation backend (auto-detected if omitted)")
    parser.add_argument("--soffice", type=str, default=None,
                        help="Path to LibreOffice binary (auto-detected if omitted)")
    parser.add_argument("--jobs", type=int, default=8,
                        help="Parallel worker count for libreoffice backend (default: 8). "
                             "Each worker uses an isolated LibreOffice profile.")
    opt = parser.parse_args()

    if opt.backend:
        backend = opt.backend
    elif opt.soffice:
        backend = "libreoffice"
    else:
        backend = detect_backend()
    if backend is None:
        print("ERROR: No recalculation backend found.\n"
              "  Install LibreOffice, or pass --soffice /path/to/soffice\n"
              "  Or on Windows, pip install pywin32")
        sys.exit(1)

    soffice_path = None
    if backend == "libreoffice":
        soffice_path = opt.soffice or find_soffice()
        if not soffice_path:
            print("ERROR: LibreOffice not found. Pass --soffice /path/to/soffice")
            sys.exit(1)
        print(f"Using LibreOffice: {soffice_path}")

    open_all_spreadsheet_in_dir(opt.dir_path, backend, soffice_path, jobs=opt.jobs)


if __name__ == "__main__":
    main()

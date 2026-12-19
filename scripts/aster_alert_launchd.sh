#!/bin/bash
# ASTER Alert without the GUI: send the release-day emails whose date has arrived.
#
# The ASTER GUI sends these itself while it is open. This runs the same pass on
# a timer, so a subscribed email still goes out on its date when the GUI is
# closed. It reads workspace/mast/alert/subscriptions.json, emails what is due
# through the SMTP settings in .env, and does nothing else: no MAST query, no
# digest, nothing for anyone who did not subscribe in the GUI.
#
#   conda activate exo                       # any python with python-dotenv
#   bash scripts/aster_alert_launchd.sh install     # hourly, and at login
#   bash scripts/aster_alert_launchd.sh status
#   bash scripts/aster_alert_launchd.sh uninstall
set -u

LABEL="com.aster.alert"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SELF="$REPO/scripts/$(basename "$0")"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$REPO/workspace/mast/alert/launchd.log"
DOMAIN="gui/$(id -u)"

run_job() {
    PY="${ASTER_ALERT_PYTHON:?ASTER_ALERT_PYTHON is not set; run install}"
    local out rc
    out="$(cd "$REPO" && "$PY" -m aster_toolkit.data_acquisition.alert --base-dir "$REPO" 2>&1)"
    rc=$?
    # Stay quiet on the usual pass, when nothing is due.
    if [ "$rc" -ne 0 ] || [ "$out" != "[aster-alert] no release-day emails due." ]; then
        echo "$(date '+%Y-%m-%d %H:%M:%S') $out"
    fi
    return "$rc"
}

install() {
    PY="${ASTER_ALERT_PYTHON:-$(command -v python || command -v python3)}"
    PY="$("$PY" -c 'import sys; print(sys.executable)')" || { echo "No python found."; exit 1; }
    (cd "$REPO" && "$PY" -c 'import dotenv, aster_toolkit.data_acquisition.alert') || {
        echo "$PY cannot import python-dotenv and the alert module."
        echo "Activate the right environment first (conda activate exo)."
        exit 1
    }
    [ -f "$REPO/.env" ] || echo "Warning: $REPO/.env not found, so no email can be sent."
    mkdir -p "$(dirname "$PLIST")" "$(dirname "$LOG")"
    "$PY" - "$PLIST" "$LABEL" "$SELF" "$PY" "$REPO" "$LOG" <<'EOF'
import plistlib, sys
plist, label, script, py, repo, log = sys.argv[1:]
with open(plist, "wb") as fh:
    plistlib.dump({
        "Label": label,
        "ProgramArguments": ["/bin/bash", script, "run-job"],
        "EnvironmentVariables": {"ASTER_ALERT_PYTHON": py},
        "WorkingDirectory": repo,
        "StartInterval": 3600,
        "RunAtLoad": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }, fh)
EOF
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null
    launchctl bootstrap "$DOMAIN" "$PLIST" || { echo "launchctl could not load $PLIST"; exit 1; }
    echo "Installed. Looks for due release-day emails every hour with $PY"
    echo "Sent emails and errors are logged to $LOG"
}

case "${1:-}" in
    install)   install ;;
    run-job)   run_job ;;
    status)    launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -E "state =|last exit code|runs =" \
                   || echo "Not installed."
               [ -s "$LOG" ] && tail -n 8 "$LOG" ;;
    uninstall) launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null; rm -f "$PLIST"; echo "Removed." ;;
    *)         sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
esac

"""Tell the user a long job finished while they were in another window.

Used when SAM2 tracking ends: you can start a run, switch to something else,
and get a desktop notification when the masks are ready.

* macOS: a Notification Centre banner via ``osascript`` (works when the app is
  started from a terminal, where Qt's own notifications usually don't), plus
  a bounce of the Dock icon.
* Windows / Linux: a tray balloon via ``QSystemTrayIcon`` when the desktop
  has a tray, plus a flashing taskbar entry.

Nothing is shown while the wormscope window itself is in front: you can
already see the result, so a popup would only get in the way.
"""

import subprocess
import sys

from PyQt6.QtWidgets import QApplication, QStyle, QSystemTrayIcon

_tray = None                     # created on first use, kept for the session


def _quote(text):
    """Text as an AppleScript string literal."""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _macos_banner(title, message):
    script = (f"display notification {_quote(message)} "
              f"with title {_quote(title)} sound name \"Glass\"")
    try:
        subprocess.Popen(["osascript", "-e", script],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def _tray_balloon(window, title, message):
    global _tray
    if not QSystemTrayIcon.isSystemTrayAvailable():
        return False
    if _tray is None:
        icon = window.windowIcon()
        if icon.isNull():
            icon = window.style().standardIcon(
                QStyle.StandardPixmap.SP_DialogApplyButton)
        _tray = QSystemTrayIcon(icon, QApplication.instance())
        _tray.setToolTip("wormscope")
    _tray.show()
    _tray.showMessage(title, message,
                      QSystemTrayIcon.MessageIcon.Information, 8000)
    return True


def notify(window, title, message, force=False):
    """Pop up a desktop notification unless `window` is the active window
    (`force=True` shows it anyway). Never raises: a notification is a nicety."""
    try:
        if not force and window.isActiveWindow():
            return
        # Dock bounce / taskbar flash until the window is looked at again.
        QApplication.alert(window, 0)
        if sys.platform == "darwin":
            _macos_banner(title, message)
        else:
            _tray_balloon(window, title, message)
    except Exception as err:                       # noqa: BLE001
        print(f"[notify] could not show a notification: {err}")

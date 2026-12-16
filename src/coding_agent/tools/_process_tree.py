"""一次 Shell 执行的平台资源及进程树回收证据。"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
from pathlib import Path


class _WindowsProcessJob:
    """将 Shell 及后代绑定到 Windows Job，父进程退出后仍可统一终止。"""

    def __init__(self, pid: int) -> None:
        import ctypes
        from ctypes import wintypes

        self._api = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in (
            ("CreateJobObjectW", [wintypes.LPVOID, wintypes.LPCWSTR], wintypes.HANDLE),
            ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            ("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                           wintypes.DWORD, wintypes.LPVOID], wintypes.BOOL),
            ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ):
            function = getattr(self._api, name)
            function.argtypes = arguments
            function.restype = result
        self._handle = self._api.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        process_handle = self._api.OpenProcess(0x0101, False, pid)
        try:
            if not process_handle or not self._api.AssignProcessToJobObject(self._handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            self._api.CloseHandle(self._handle)
            self._handle = None
            raise
        finally:
            if process_handle:
                self._api.CloseHandle(process_handle)

    def stop(self) -> None:
        import ctypes

        if self._handle and not self._api.TerminateJobObject(self._handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self._handle:
            self._api.CloseHandle(self._handle)
            self._handle = None

    async def wait(self) -> None:
        import ctypes

        while True:
            accounting = ctypes.create_string_buffer(48)
            if not self._api.QueryInformationJobObject(self._handle, 1, accounting, 48, None):
                raise ctypes.WinError(ctypes.get_last_error())
            if int.from_bytes(accounting.raw[40:44], "little") == 0:
                return
            await asyncio.sleep(0.01)


class WindowsProcessTree:
    def __init__(self) -> None:
        self.job: _WindowsProcessJob | None = None

    async def spawn(self, command: str, workdir: Path) -> asyncio.subprocess.Process:
        # 命令在绑定 Job 后才放行。ExitProcess 保留完整的 Windows 退出码。
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import ctypes,subprocess,sys; sys.stdin.buffer.read(1); "
            "exit_code = subprocess.call(sys.argv[1], shell=True); "
            "ctypes.windll.kernel32.ExitProcess(ctypes.c_uint32(exit_code))", command,
            cwd=str(workdir), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            self.job = _WindowsProcessJob(child.pid)
        except OSError:
            if child.returncode is None:
                child.kill()
            await child.communicate()
            raise
        child.stdin.write(b"1")
        await child.stdin.drain()
        child.stdin.close()
        return child

    def stop(self) -> None:
        self.job.stop()

    async def wait(self, process: asyncio.subprocess.Process) -> int:
        exit_code = await process.wait()
        # 即便 Shell 退出、输出管道关闭，脱离管道的后代仍可能在 Job 中。
        await self.job.wait()
        return exit_code

    async def release(self) -> None:
        if self.job is not None:
            try:
                self.job.stop()
                await asyncio.wait_for(self.job.wait(), timeout=5)
            finally:
                self.job.close()


class LinuxProcessTree:
    def __init__(self) -> None:
        self.control: socket.socket | None = None
        self.evidence_received = False

    async def spawn(self, command: str, workdir: Path) -> asyncio.subprocess.Process:
        self.control, peer = socket.socketpair()
        self.control.setblocking(False)
        try:
            return await asyncio.create_subprocess_exec(
                sys.executable, str(Path(__file__).with_name("_process_supervisor.py")),
                str(peer.fileno()), command, pass_fds=(peer.fileno(),), start_new_session=True,
                cwd=str(workdir), stdin=subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
        finally:
            peer.close()

    def stop(self) -> None:
        if not self.evidence_received:
            try:
                self.control.send(b"stop")
            except (BrokenPipeError, ConnectionResetError):
                pass  # 是否已回收仍由 wait 检查监管进程的证据。

    async def wait(self, process: asyncio.subprocess.Process) -> int:
        evidence = bytearray()
        while not evidence.endswith(b"\n"):
            chunk = await asyncio.get_running_loop().sock_recv(self.control, 4096)
            if not chunk or len(evidence) + len(chunk) > 8192:
                raise RuntimeError("Shell supervisor exited without process-tree completion evidence")
            evidence.extend(chunk)
        try:
            status = json.loads(evidence)
        except ValueError as exc:
            raise RuntimeError("Invalid Shell supervisor completion evidence") from exc
        if not isinstance(status, dict):
            raise RuntimeError("Invalid Shell supervisor completion evidence")
        if not status.get("tree_stopped"):
            raise RuntimeError(status.get("error", "Shell process-tree cleanup unconfirmed"))
        if type(status.get("exit_code")) is not int:
            raise RuntimeError("Shell supervisor did not report the command exit code")
        self.evidence_received = True
        if await process.wait() != 0:
            raise RuntimeError("Shell supervisor failed after reporting completion")
        return status["exit_code"]

    async def release(self) -> None:
        if self.control is not None:
            self.control.close()

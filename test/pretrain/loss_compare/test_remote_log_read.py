"""Check that remote log reads verify SSH hosts and avoid shell expansion."""

from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, MagicMock, patch


SOURCE = Path(__file__).with_name("compare_diff.py")


class RemoteLogReadTest(unittest.TestCase):
    def test_read_uses_sftp_and_known_hosts(self):
        paramiko = ModuleType("paramiko")
        paramiko.RSAKey = Mock()
        paramiko.RejectPolicy = Mock()
        client = MagicMock()
        sftp = MagicMock()
        remote = MagicMock()
        paramiko.SSHClient = Mock(return_value=client)
        client.__enter__.return_value = client
        client.open_sftp.return_value.__enter__.return_value = sftp
        sftp.open.return_value.__enter__.return_value = remote
        remote.read.return_value = b"test log"
        modules = {
            "paramiko": paramiko,
            "numpy": ModuleType("numpy"),
            "matplotlib": ModuleType("matplotlib"),
            "matplotlib.pyplot": ModuleType("matplotlib.pyplot"),
        }
        with patch.dict(sys.modules, modules), patch.object(
            sys, "path", [str(SOURCE.parent), *sys.path]
        ):
            helpers = runpy.run_path(str(SOURCE))
        load = helpers["_load_remote_file"]
        load.__globals__["_process_logs"] = Mock(return_value=("loss", "lr"))
        path = "/logs/run with spaces; literal.log"
        self.assertEqual(load("example.invalid", "user", file_path=path), ("loss", "lr"))
        client.load_system_host_keys.assert_called_once()
        client.set_missing_host_key_policy.assert_called_once_with(paramiko.RejectPolicy.return_value)
        sftp.open.assert_called_once_with(path, "rb")
        client.exec_command.assert_not_called()
        client.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()

"""Repository documentation may evolve without repacking frozen experiment ZIPs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tools.restore_incremental import restore


def checksum(value):
    return hashlib.sha256(value).hexdigest()


class DocumentationRestoreTests(unittest.TestCase):
    def fixture(self, folder):
        root = folder / 'project'; root.mkdir()
        archive = folder / 'base.zip'
        with zipfile.ZipFile(archive, 'w') as bundle:
            bundle.writestr('README.md', b'old documentation\n')
            bundle.writestr('data/example.txt', b'frozen data\n')
        record = dict(archive='base.zip', bytes=archive.stat().st_size,
            sha256=checksum(archive.read_bytes()))
        rule = dict(path='README.md', sha256=checksum(b'new documentation\n'),
            previous_sha256=[checksum(b'old documentation\n')])
        return root, dict(archives=[record], repository_file_updates=[rule])

    def test_preserve_exact_newer_documentation(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); root, metadata = self.fixture(folder)
            (root/'README.md').write_bytes(b'new documentation\n')
            restore(metadata, folder, root)
            self.assertEqual((root/'README.md').read_bytes(), b'new documentation\n')
            self.assertEqual((root/'data/example.txt').read_bytes(), b'frozen data\n')

    def test_unknown_local_edit_stops_before_any_write(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); root, metadata = self.fixture(folder)
            (root/'README.md').write_bytes(b'private local edit\n')
            with self.assertRaises(ValueError): restore(metadata, folder, root)
            self.assertFalse((root/'data').exists())

    def test_unknown_archive_revision_stops(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); root, metadata = self.fixture(folder)
            (root/'README.md').write_bytes(b'new documentation\n')
            metadata['repository_file_updates'][0]['previous_sha256'] = [checksum(b'unrelated\n')]
            with self.assertRaises(ValueError): restore(metadata, folder, root)

    def test_check_only_does_not_write(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); root, metadata = self.fixture(folder)
            (root/'README.md').write_bytes(b'new documentation\n')
            restore(metadata, folder, root, check_only=True)
            self.assertFalse((root/'data').exists())

    def test_increment_only_accepts_published_documentation(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); root, metadata = self.fixture(folder)
            (root/'README.md').write_bytes(b'new documentation\n')
            manifest = dict(files=[],project_files=[dict(path='README.md',sha256=checksum(b'old documentation\n'))])
            source = root/'base-manifest.json'; source.write_text(json.dumps(manifest),encoding='utf-8')
            metadata['base_manifest']=dict(path='base-manifest.json',sha256=checksum(source.read_bytes()))
            metadata['archives'][0]['role']='FR_MT_increment'
            restore(metadata,folder,root,increment_only=True)
            self.assertEqual((root/'README.md').read_bytes(),b'new documentation\n')

    def test_duplicates_and_traversal_rejected(self):
        for unsafe in (False, True):
            with tempfile.TemporaryDirectory() as name:
                folder = Path(name); root, metadata = self.fixture(folder)
                if unsafe: metadata['repository_file_updates'][0]['path']='../escape'
                else: metadata['repository_file_updates']*=2
                with self.assertRaises(ValueError): restore(metadata,folder,root)


if __name__ == '__main__': unittest.main()

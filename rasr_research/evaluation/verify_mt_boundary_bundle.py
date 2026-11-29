"""Verify scoped backup hashes and both metric sets, without loading/fitting models."""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import hashlib
import io
import json
import zipfile
import numpy as np
from rasr_research.evaluation.evaluate_mt_boundary import verify_boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as bundle:
        manifest = json.loads(bundle.read('backup-manifest.json'))
        for row in manifest['files']:
            value = hashlib.sha256()
            with bundle.open(row['path']) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    value.update(chunk)
            assert value.hexdigest() == row['sha256']
        result = json.loads(bundle.read('evidence/confirmation.json'))
        for arm, item in result['arms'].items():
            saved = np.load(io.BytesIO(bundle.read('scores/' + arm + '/continuous_scores.npz')))
            verify_boundary(saved, item['metrics'], item['nominal_threshold'])
        assert manifest['group']['above_archive'] and not manifest['group']['above_same_rule_control']
        print('ALL BUNDLE HASHES AND BOTH METRIC SETS VERIFIED; B3 above archive but below paired B0', flush=True)


if __name__ == '__main__':
    main()

"""Publish the seventeen selected formal experiments after explicit approval.

Uses existing Windows Git credentials in memory only. Does not train, generate,
rewrite run results, force-push, modify main, or upload other experiment models.
"""
import argparse
import base64
import hashlib
import http.client
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from organize_formal import upload_allowed, project_files, PUBLIC, ARCHIVE_NAME

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'formal_experiments'
REPO = 'heyanggg/genGcad'
PLAN = json.loads((ROOT / 'configs/publication.json').read_text(encoding='utf-8'))
BRANCH = PLAN['branch']
TAG = PLAN['release_tag']
BASE = '/repos/' + REPO


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class GitHub:
    def __init__(self):
        assert os.name == 'nt'
        credentials = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n',
            cwd=ROOT, capture_output=True, text=True, timeout=30,
            env=dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never'))
        self.token = dict(line.split('=', 1) for line in credentials.stdout.splitlines() if '=' in line).get('password')
        if credentials.returncode or not self.token:
            raise RuntimeError('Existing GitHub authorization unavailable; credential values are never printed or saved')

    def api(self, method, path, payload=None):
        request = urllib.request.Request('https://api.github.com' + path,
            data=None if payload is None else json.dumps(payload).encode(), method=method,
            headers={'Authorization': 'Bearer ' + self.token, 'Accept': 'application/vnd.github+json',
                     'User-Agent': 'SmartGen-formal-organization', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.load(response)

    def inspect(self):
        repo = self.api('GET', BASE)
        head = self.branch_head()
        releases = self.api('GET', BASE + '/releases?per_page=100')
        result = dict(repository=REPO, private=repo['private'], branch=BRANCH, head=head,
            releases=[dict(id=r['id'], tag=r['tag_name'], name=r['name'], url=r['html_url'],
                           assets=[dict(name=a['name'], size=a['size'], digest=a.get('digest')) for a in r['assets']]) for r in releases])
        write(SUITE / '_internal/remote-before.json', result)
        print('REMOTE ' + json.dumps(result), flush=True)
        return result

    def branch_head(self):
        try:
            return self.api('GET', BASE + '/git/ref/heads/' + BRANCH)['object']['sha']
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            return None

    def checked_head(self):
        head = self.branch_head()
        if head is not None:
            receipt = SUITE / '_internal/publish-progress.json'
            if not receipt.exists() or read(receipt).get('branch') != BRANCH or read(receipt).get('head') != head:
                raise RuntimeError('Target branch already exists without this publication receipt; stop and confirm, never overwrite')
        return head

    def publish(self):
        verification = read(SUITE / '_internal/verification.json'); assert verification['verified'] and verification['groups'] == 17
        receipt = read(SUITE / '_internal/bundle-receipt.json')
        assert receipt['archive'] == ARCHIVE_NAME, 'Rebuild the held bundle after code reorganization'
        assert receipt['groups'] == 17 and receipt['Gen_GCAD_groups_included']
        assert receipt['layout'] == 'project_code_at_root_results_in_formal_experiments'
        assert not (SUITE / 'code').exists()
        for item in receipt['archives']:
            archive=ROOT/'rasr_research/backups'/item['archive']
            assert sha(archive)==item['sha256'] and archive.stat().st_size==item['bytes']
        for item in read(SUITE / '_internal/release-manifest.json')['project_files']:
            assert sha(ROOT / item['path']) == item['sha256'], 'Source changed after packing; rebuild and verify'
        acceptance = read(SUITE / '_internal/migration-verification.json')
        assert acceptance['verified'] and acceptance['completed_commands'] == acceptance['planned_commands']
        assert acceptance['bundle_set_sha256'] == receipt['bundle_set_sha256'], 'Offline extraction must verify BOTH exact archives'
        self.checked_head()
        publication = dict(github_uploaded=False, repository=REPO, branch=BRANCH, groups=17,
                           bundle_set_sha256=receipt['bundle_set_sha256'], bytes=receipt['bytes'])
        self.publish_tree(publication)
        head = publication['remote_commit']
        body = ('正式实验集中归档：9组 Gen+GCAD 和8组 Gen+GCAD+RaSR。'
                '各组 report、result、config 分别保存报告、指标和配置，完整日志和原始记录保存在 _internal。'
                '两个互补压缩包共同包含17组的数据、模型、共用数据、代码及校验清单，需解压到同一目录。'
                '不包含其他实验或未采用消融。此次仅整理归档，没有运行新实验。')
        try:
            release = self.api('GET', BASE + '/releases/tags/' + TAG)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            release = self.api('POST', BASE + '/releases', dict(tag_name=TAG, target_commitish=head,
                name='17组 Gen+GCAD 与 Gen+GCAD+RaSR 可迁移正式实验', body=body, draft=False, prerelease=False))
        uploaded=[]
        for item in receipt['archives']:
            archive=ROOT/'rasr_research/backups'/item['archive']
            asset=self.upload_asset(release,item,archive)
            uploaded.append(dict(item,url=asset['browser_download_url'],github_digest=asset['digest']))
        self.api('PATCH',BASE+'/releases/'+str(release['id']),dict(name='17组 Gen+GCAD 与 Gen+GCAD+RaSR 可迁移正式实验',body=body))
        publication.update(github_uploaded=True,release_url=release['html_url'],archives=uploaded,new_experiments=0)
        self.publish_tree(publication)
        write(SUITE/'_internal/publication.json',publication)
        print('PUBLISHED '+json.dumps(publication),flush=True)

    def upload_asset(self,release,receipt,archive):
        assets = self.api('GET', BASE + '/releases/' + str(release['id']) + '/assets')
        asset = next((a for a in assets if a['name'] == archive.name), None)
        if asset is None:
            connection = http.client.HTTPSConnection('uploads.github.com', timeout=60)
            connection.putrequest('POST', BASE + '/releases/' + str(release['id']) + '/assets?name=' + urllib.parse.quote(archive.name))
            for key, value in {'Authorization': 'Bearer ' + self.token, 'User-Agent': 'SmartGen-formal-organization',
                               'Content-Type': 'application/zip', 'Content-Length': str(receipt['bytes'])}.items():
                connection.putheader(key, value)
            connection.endheaders(); uploaded = 0
            with archive.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    connection.send(chunk); uploaded += len(chunk)
                    if uploaded % (16 * 1024 * 1024) == 0:
                        print('UPLOADED_BYTES ' + str(uploaded), flush=True)
            response = connection.getresponse(); raw = response.read()
            if response.status != 201:
                raise RuntimeError('Upload HTTP ' + str(response.status) + '; inspect existing asset before retrying')
            asset = json.loads(raw); connection.close()
        assert asset['size'] == receipt['bytes'] and asset.get('digest') == 'sha256:' + receipt['sha256']
        return asset

    def publish_tree(self, publication):
        head = self.checked_head()
        # Only small text belongs in Git; large files are in the verified Release.
        additions = []
        for path in sorted(SUITE.rglob('*')):
            if not path.is_file() or path.suffix not in ('.txt', '.json', '.html', '.py', '.yml', '.ini'):
                continue
            rel = path.relative_to(SUITE)
            if not upload_allowed(rel):
                continue
            if 'data' in rel.parts or 'models' in rel.parts or rel.parts[0] == 'datasets':
                continue
            if path.name in ('remote-before.json', 'publication.json'):
                continue
            actual = PUBLIC / path.name if rel.as_posix() in ('results.json', 'directory.txt', 'index.html', 'usage.txt') else path
            additions.append((path.relative_to(ROOT).as_posix(), actual.read_bytes().decode('utf-8')))
        for path in [ROOT / 'README.md', ROOT / 'tools/organize_formal.py', Path(__file__), ROOT / 'tests/test_formal_organization.py']:
            additions.append((path.relative_to(ROOT).as_posix(), path.read_text(encoding='utf-8')))
        additions.append(('.gitignore', (ROOT / '.gitignore').read_text(encoding='utf-8')))
        additions.append(('.gitattributes', (ROOT / '.gitattributes').read_text(encoding='utf-8')))
        for path in project_files():
            additions.append((path.relative_to(ROOT).as_posix(), path.read_bytes().decode('utf-8')))
        additions.append(('release.json', (PUBLIC / 'release.json').read_text(encoding='utf-8')))
        additions.append(('formal_experiments/_internal/migration-verification.json',
                          (SUITE / '_internal/migration-verification.json').read_text(encoding='utf-8')))
        clean = dict(schema_version=2, repository='https://github.com/' + REPO, formal_groups=[],
            selected_group_count=17, Gen_GCAD_group_count=9, Gen_GCAD_RaSR_group_count=8,
            overview='formal_experiments/results.json')
        clean['formal_groups']=read(PUBLIC/'results.json')['groups']
        additions.append(('formal_experiments/registry.json', json.dumps(clean, ensure_ascii=False, indent=2) + '\n'))
        additions.append(('formal_experiments/_internal/publication.json', json.dumps(publication, ensure_ascii=False, indent=2) + '\n'))
        # Git Data API uses content-addressed blobs and one non-force branch update.
        # Batch a bounded tree payload; avoid thousands of individual blob requests.
        additions = dict(additions)
        tree_items = [dict(path=name, mode='100644', type='blob', content=content) for name, content in additions.items()]
        # Build a clean whitelist tree, never inherit mixed local/remote history.
        total = sum(len(content.encode()) for content in additions.values())
        print('GIT_TEXT files=' + str(len(additions)) + ' bytes=' + str(total), flush=True)
        tree = self.api('POST', BASE + '/git/trees', dict(tree=tree_items))
        commit = self.api('POST', BASE + '/git/commits', dict(message='Publish portable SmartGen with seventeen formal experiments', tree=tree['sha'], parents=[head] if head else []))
        if head:
            self.api('PATCH', BASE + '/git/refs/heads/' + BRANCH, dict(sha=commit['sha'], force=False))
        else:
            self.api('POST', BASE + '/git/refs', dict(ref='refs/heads/' + BRANCH, sha=commit['sha']))
        write(SUITE / '_internal/publish-progress.json', dict(branch=BRANCH, head=commit['sha']))
        assert self.api('GET', BASE + '/git/ref/heads/' + BRANCH)['object']['sha'] == commit['sha']
        remote = self.api('GET', BASE + '/contents/formal_experiments/results.json?ref=' + commit['sha'])
        assert json.loads(base64.b64decode(remote['content'])) == read(PUBLIC / 'results.json')
        publication.update(remote_commit=commit['sha'], remote_parent=head, remote_metrics_verified=True, main_branch_changed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('inspect', 'publish'), required=True)
    parser.add_argument('--allow-upload', action='store_true', help='Use only after fresh human authorization on the intended network')
    args = parser.parse_args()
    if args.action == 'publish' and not args.allow_upload:
        print('UPLOAD HELD: wait for the human to connect laboratory Wi-Fi and explicitly resume; no network request made.', flush=True)
        return
    client = GitHub()
    getattr(client, args.action)()


if __name__ == '__main__':
    main()

"""One registered replacement for a lost gRPC session. No policy or start changes."""
import datetime, fcntl, json, time
from pathlib import Path
from hybrid_launch import D, H, LIMIT, alive, atomic, digest, read, shell, stamp

ORIGINAL = H / 'whole-support'
RESUME = H / 'support-retry-7'
JOB = '102642'
INDEX = 7
PIN = 'fa5b0fe3d7ea56cb9ed59426a3e5eb51d0b04df5334b03d0c9be8a5695d35503'
ERROR = '9b74da58265393bfb72f88b748f05cd48e01277c1dbe781a76c2e5bcba06324e'
PARENT = '102113'
FILES = ('plan.json', 'source', 'sources.json')


def check_interruption():
    assert __debug__ and digest(ORIGINAL / 'sources.json') == PIN
    assert (ORIGINAL / 'job.id').read_text().strip() == JOB
    log = ORIGINAL / f'logs/learn-{JOB}-{INDEX}.log'
    failed = ORIGINAL / JOB / str(INDEX)
    assert not (failed / 'summary.json').exists()
    assert digest(log) == ERROR and 'StatusCode.DEADLINE_EXCEEDED' in log.read_text()
    assert read(failed / 'run/progress.json')['tick'] == 1600
    f, = failed.glob('run/episodes/*/env_0000/episode_000000/events.jsonl')
    with f.open() as stream:
        hits = [json.loads(line)['point'] for line in stream if '"type": "score_point"' in line]
    assert hits == ['1a_lid_lifted_1cm', '1b_lid_stable_open', '2_part_lifted_1cm',
                    '3_part_in_box_stable', '4a_sponge_picked_up']
    plan = read(ORIGINAL / 'plan.json')
    assert len(plan) == 20 and plan[INDEX]['scene'] == 3010
    assert digest(ORIGINAL / 'plan.json') == read(ORIGINAL / 'sources.json')[str(ORIGINAL / 'plan.json')]
    assert all(x == dict(plan[INDEX], scene=x['scene']) for x in plan)
    return plan[INDEX]


def retry_meta():
    assert all((RESUME / name).resolve(strict=True) == (ORIGINAL / name).resolve(strict=True) for name in FILES)
    job = (RESUME / 'job.id').read_text().strip()
    rec = read(RESUME / 'attempt.json')
    assert job.isdigit() and rec['job'] == job and rec['row'] == INDEX
    assert rec['failure_log'] == ERROR and rec['source_digest'] == PIN and rec['prior'] == JOB + '_3'
    return job


def dependency():
    from hybrid_budget import queue, available, serial_parents
    from shared_slots import throttle
    from htx_jobs import logical
    jobs = logical(queue())
    assert not any(j[0] == JOB + '_3' for j in jobs)
    group = [j for j in jobs if j[0].split('_')[0] == PARENT]
    assert (H / 'rl-wall-b/job.id').read_text().strip() == PARENT
    for p in H.glob('*/predecessor.txt'):
        assert p.read_text().strip().split('_')[0] != PARENT or p.parent == RESUME
    if not group:
        assert available(jobs) >= 1
        return []
    assert all(j[0].startswith(PARENT + '_') and j[1] == 'ecm-hyb-rl-wall-b' and
               j[-1] == 1 and j[2] in ('PENDING', 'RUNNING') for j in group)
    assert sum(j[2] == 'RUNNING' for j in group) <= 1
    if len(group) > 1:
        pend = next(j for j in group if j[2] == 'PENDING')
        assert throttle(PARENT, pend[0]) == 1
    assert not any(v.split('_')[0] == PARENT for v in serial_parents().values())
    assert available([j for j in jobs if j not in group]) >= 1
    return ['--dependency=afterany:' + PARENT]


def submit():
    from htx_jobs import record
    from hybrid_budget import available, queue
    check_interruption()
    with (D / 'match-submit.lock').open('a') as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        if (RESUME / 'job.id').exists():
            print('Already submitted', retry_meta())
            return
        assert alive() and time.time() + 3100 < LIMIT and not any((d / 'STOP').exists() for d in (ORIGINAL, RESUME))
        assert (ORIGINAL / JOB / '6/summary.json').is_file()
        assert 'FAILED' in shell('sacct', '-nX', '-j', JOB + '_3', '--format=State')
        assert all(digest(ORIGINAL / 'source' / k) == v for k, v in read(ORIGINAL / 'sources.json').items())
        (RESUME / 'logs').mkdir(parents=True, exist_ok=True)
        for name in FILES:
            f = RESUME / name
            if not f.exists():
                f.symlink_to((ORIGINAL / name).resolve(strict=True), target_is_directory=name == 'source')
            assert f.resolve(strict=True) == (ORIGINAL / name).resolve(strict=True)
        script_sha = digest(Path('pilot/hybrid.sh'))
        dep = dependency()
        if dep:
            atomic(RESUME / 'predecessor.txt', PARENT)
        job = shell('sbatch', '--parsable', *dep, '-p', 'raus', '-c', '9', '--mem=88G',
                    '--gres=gpu:1', '--no-requeue', '--time=50',
                    '--deadline=' + datetime.datetime.fromtimestamp(LIMIT).strftime('%Y-%m-%dT%H:%M:%S'),
                    '--array=3-3%1', '--export=ALL,GALBOT_LEARN_ROW=7', '-J', 'htx',
                    '-o', str(RESUME / 'logs/%A-%a.log'), 'pilot/hybrid.sh', RESUME.name, PIN).split(';')[0].strip()
        assert job.isdigit()
        atomic(RESUME / 'job.id', job)
        rec = dict(job=job, row=INDEX, prior=JOB + '_3', original_tick=1600, failure_log=ERROR,
                   source_digest=PIN, script_sha=script_sha, dependency=dep)
        atomic(RESUME / 'attempt.json', json.dumps(rec, indent=2))
        assert retry_meta() == job
        record(job, 'ecm-hyb-support-retry-7')
        print('Retry', job, dep, 'free', available(queue()))
        with Path('log.md').open('a') as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            log.write(f'\n### {stamp()} · Interrupted r09 development start\n\nJob {job} reruns just row 7 from reset on 3010. The participant step in 102642 task 3 timed out after the five early points. Last heartbeat was tick 1600. No wipe or replacement point was seen. The neighboring run and failed attempt remain intact. The plan and source fingerprint {PIN} are identical. Charge one slot after {PARENT}. Exclude the partial attempt from totals and label the rerun.\n')


if __name__ == '__main__':
    submit()

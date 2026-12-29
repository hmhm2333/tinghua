"""Run on a Mac with the matching Tinghua atelier build. Never permit fallback."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_studio(key, path):
    from tinghua.actions import evaluate
    from tinghua.desk import Desk
    from tinghua.painting import Painting
    from tinghua.studies.samples import sample
    from tinghua.work import Work

    p = sample(key)
    if key == 'ink':
        p.actions[-1].setdefault('params', {})['settle'] = 2
    if key == 'wash-ink':
        p.actions[-1]['params']['water'] = 0.
    final, info, _ = evaluate(p.actions, p.canvas, p.recipe, 0)
    check(info['api'] == 'Metal', f'{key} did not select Metal')
    blank = Painting(key, p.canvas.width, p.canvas.height).save(path)
    check(final != blank.rgb, f'{key} remained blank')
    with closing(Desk(path, continuous=True)) as desk:
        live = desk.live

        def step(op, **kwargs):
            return live.call(op, frame=live.frame, **kwargs)

        step('start', current=blank.current, edits=[dict(a, op='add', top=True) for a in p.actions])
        for i, row in enumerate(p.actions):
            if row['kind'] == 'contact':
                check(step('next', fraction=.48)['in_stroke'], f'{key} {i} missing partial')
                cold = evaluate(live.visible.actions, p.canvas, p.recipe, 0)[0]
                check(cold == live.visible.rgb, f'{key} {i} partial replay differs')
                step('next', fraction=1.)
            else:
                step('next')
        check(live.visible.rgb == final, f'{key} completed playback differs')
        step('accept')
    check(Work.open(path).rgb == final, f'{key} saved replay differs')
    return sha256(final).hexdigest()


def main():
    if sys.platform != 'darwin':
        raise SystemExit('Real macOS Metal hardware required')
    os.environ['TINGHUA_DEVICE'] = 'metal'
    from tinghua import brush, demo, platform_backend
    from tinghua.atelier.works import STUDIOS

    report = platform_backend.capabilities()
    print(json.dumps(report), flush=True)
    for name in ('ordinary', 'atelier'):
        check(report[name]['backend'] == 'metal', f'{name} Metal unavailable')
    strokes = demo.flower()
    metal = brush.render(strokes)
    os.environ['TINGHUA_DEVICE'] = 'cpu'
    check(metal == brush.render(strokes), 'plain Metal and CPU pixels differ')
    os.environ['TINGHUA_DEVICE'] = 'metal'
    print('plain Metal matches CPU', flush=True)
    with TemporaryDirectory() as folder:
        for key in STUDIOS:
            print(key, flush=True)
            print(check_studio(key, Path(folder) / (key + '.th')), flush=True)
    print(f'PASS  plain and {len(STUDIOS)} studio materials on Metal')


if __name__ == '__main__':
    main()

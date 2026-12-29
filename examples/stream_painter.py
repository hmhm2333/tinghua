"""Two wings on default blank paper. Use as the desk's streaming painter."""
from base64 import b64decode
import json
import sys


def wing(key, xy):
    return dict(op='add', id=key, owner='bird', top=True, xy=xy,
                w=[.6, 2.8, 3.6, 2.4, 1.3], p=[.4, .8, 1, .8, .6],
                rgb=[33, 61, 79])


def main():
    first_png = None
    for line in sys.stdin:
        view = json.loads(line)
        png = b64decode(view['png'], validate=True)
        strokes = view['strokes']
        if first_png is None:
            canvas = view['canvas']
            if (canvas['design'] != [480, 360] or canvas.get('paper', 'plain') != 'plain'
                    or strokes or view.get('actions')):
                raise ValueError('请用默认空白纸演示飞鸟')
            first_png = png
            edit = wing('left', [117, 137, 155, 133, 190, 141, 219, 158, 240, 182])
            note = '先画左翼'
            done = False
        else:
            if png == first_png or len(strokes) != 1 or strokes[0]['id'] != 'left':
                raise ValueError('尚未看到左翼的画面与源笔')
            x, y = strokes[0]['xy'][-2:]
            edit = wing('right', [x, y, x+21, y-31, x+50, y-54, x+83, y-67, x+117, y-69])
            note = '从左翼收笔处接出右翼'
            done = True
        print(json.dumps(dict(frame=view['frame'], edits=[edit], note=note,
                              done=done), ensure_ascii=False), flush=True)
        if done:
            break


if __name__ == '__main__':
    main()

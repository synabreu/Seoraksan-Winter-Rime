#!/usr/bin/env python3
"""Seoraksan winter | build a new edit without touching the release media."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from fractions import Fraction

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build'
PROJECT = ROOT / 'project'
ASSETS = ROOT / 'assets'
FF = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y']
COUNT = 24
SECONDS = 7.5
FRAMES = 450
FPS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_shots():
    """Indices are timeline slots. All cuts stay on exact 450-frame boundaries."""
    with (PROJECT/'shots.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == COUNT, 'Expected 24 shots')
    for i, r in enumerate(rows):
        require(i == int(r['id']) and float(r['from_s']) == i*SECONDS, f'Slot mismatch: {i}')
        walk = r['kind'] == 'walk'
        require(walk or r['kind'] == 'pan', f'Unknown camera: {i}')
        for name, low, high in [('travel', 0, .22), ('yaw', -5, 5), ('pitch', -3, 3),
                                ('wind', -3, 3), ('snow', 0, 4)]:
            require(low <= float(r[name]) <= high, f'Invalid {name} in shot {i}')
        if walk:
            require(float(r['yaw']) == float(r['pitch']) == 0, f'Walk must be straight: {i}')
        else:
            require(float(r['travel']) == 0, f'Pan must be stationary: {i}')
        require(not any(c in r['number']+r['caption'] for c in '{}\\\r\n'),
                'Use plain text in caption and number')
    return rows


def probe(file):
    return json.loads(sp.check_output(['ffprobe', '-v', 'error', '-show_streams',
        '-show_chapters', '-show_format', '-of', 'json', str(file)]))


def packet_check(file, frames, size=(1920, 1080)):
    info = probe(file)
    v = next(t for t in info['streams'] if t['codec_type'] == 'video')
    require(v['codec_name'] == 'h264' and v['pix_fmt'] == 'yuv420p' and
            (v['width'], v['height']) == size and int(v['nb_frames']) == frames and
            Fraction(v['avg_frame_rate']) == FPS and v['time_base'] == '1/15360' and
            v['start_pts'] == 0 and v['duration_ts'] == frames*256, f'Unexpected video in {file}')
    packets = json.loads(sp.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'packet=pts,flags', '-of', 'json', str(file)]))['packets']
    require(sorted(p['pts'] for p in packets) == list(range(0, frames*256, 256)),
            'Repeated or missing frame timestamps')
    keys = {p['pts'] for p in packets if 'K' in p['flags']}
    require(all(i*256 in keys for i in range(0,frames,FRAMES)), 'Missing keyframe at a cut')
    return info


def verify(file, decode=False):
    info = packet_check(file, FRAMES*COUNT)
    a = next(t for t in info['streams'] if t['codec_type'] == 'audio')
    require(a['codec_name']=='aac' and int(a['sample_rate']) == 48000 and a['channels']==2
            and a['start_pts']==0 and abs(float(a['duration'])-180)<.002,
            'Expected 180 seconds of 48 kHz stereo audio')
    ch = info['chapters']
    require(len(ch)==9 and float(ch[0]['start_time'])==0 and float(ch[-1]['end_time'])==180
        and all(float(x['end_time']) > float(x['start_time']) for x in ch)
        and all(x['end_time']==y['start_time'] for x,y in zip(ch,ch[1:])),
        'Expected nine continuous chapters')
    require(abs(float(info['format']['duration'])-180)<.002, 'Expected 180 s')
    if decode:
        sp.run(FF+['-xerror','-i',str(file),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
    print(f'OK  {file.name}  |  1920×1080  60 fps  10800 frames  180 s  AAC 48 kHz stereo  9 chapters')


def build_renderer():
    binary = BUILD / ('render.exe' if os.name == 'nt' else 'render')
    cpp = ROOT/'src/render.cpp'
    if binary.exists() and binary.stat().st_mtime_ns > cpp.stat().st_mtime_ns:
        return binary
    compiler = os.environ.get('CXX', 'g++')
    args = [compiler, '-O3','-std=c++17',str(cpp),'-o',str(binary)]
    if sys.platform != 'darwin' and os.environ.get('OPENMP','1') != '0':
        args.insert(1, '-fopenmp')
    sp.run(args, check=True)
    return binary


def plate(i, dest):
    # The first frame precedes the place label. The inset also excludes the
    # fixed logo, which we apply as a separate screen-space layer after projection.
    still = ASSETS/f'stills/{i:02}.png'
    src = still if still.is_file() else ASSETS/f'shots/{i:02}.mp4'
    vf = '' if src == still else 'crop=1696:954:112:0,'
    vf += 'scale=1920:1080:flags=lanczos,format=rgb24'
    sp.run(FF+['-threads','2','-i',str(src),'-vf',vf,'-frames:v','1',
               '-an','-f','rawvideo',str(dest)],check=True)
    require(dest.stat().st_size == 1920*1080*3, f'Could not decode {src}')


def overlays(row):
    text = (PROJECT/'overlay.ass').read_text(encoding='utf-8')
    if not row['caption']:
        return text.split('; CHAPTER')[0]
    return text.replace('#NUMBER#', row['number']).replace('#NAME#',row['caption'])


def render(binary, r, depth_dir, *, preview=False, still=False):
    i = int(r['id'])
    out = BUILD/('proof' if still else 'preview' if preview else 'shots')
    out.mkdir(parents=True,exist_ok=True)
    width, height = (960,540) if preview else (1920,1080)
    n, start = (1, 120) if still else (FRAMES, 0)
    framesize = f'{width}x{height}'
    dest = out/(f'{i:02}.jpg' if still else f'{i:02}.mp4')
    print(f'{dest.relative_to(ROOT)}  {r["description"]}',flush=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        work = Path(temp)
        plate(i,work/'plate.rgb')
        (work/'layer.ass').write_text(overlays(r),encoding='utf-8')
        geom = (depth_dir/f'{i:02}.f32').resolve()
        args = [str(binary), 'plate.rgb', str(geom), str(i), r['kind'], r['travel'],
                r['yaw'],r['snow'],r['wind'],str(width),str(height),str(n),str(start),r['pitch']]
        ff = FF+['-f','rawvideo','-pix_fmt','rgb24','-s:v',framesize,'-r',str(FPS),'-i','-']
        if preview:
            ff += ['-ss',str(i*SECONDS),'-t','7.5','-i',str(ASSETS/'mix.m4a'),
                   '-map','0:v','-map','1:a','-c:a','aac','-b:a','192k']
        else:
            ff += ['-an']
        # Set the local clock before ASS so still proofs at 2 s include the titles.
        filters = ['setpts=PTS+2/TB'] if still else []
        if i==23:
            filters += ['fade=out:st=6.26:d=1.22']
        filters += ['scale=out_color_matrix=bt709:out_range=tv','format=yuv420p','ass=layer.ass']
        if still:
            filters += ['setpts=PTS-STARTPTS']
        ff += ['-vf',','.join(filters),'-map_metadata','-1','-map_chapters','-1']
        if still:
            ff += ['-frames:v','1','-q:v','2']
        else:
            ff += ['-c:v','libx264','-threads','4','-crf','17','-preset','veryfast',
                   '-profile:v','high','-level:v','4.2','-pix_fmt','yuv420p','-colorspace','bt709',
                   '-color_range','tv','-video_track_timescale','15360','-movflags','+faststart']
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS',str(min(6,max(1,(os.cpu_count() or 4)-2))))
        with sp.Popen(args, stdout=sp.PIPE, cwd=work, env=env) as proc:
            try:
                result=sp.run(ff+[dest.name],stdin=proc.stdout,cwd=work)
            finally:
                proc.stdout.close()
            require(proc.wait()==0 and result.returncode==0, f'Render failed for {i}')
        if not still:
            packet_check(work/dest.name,n,(width,height))
        (work/dest.name).replace(dest)


def edit(use,audio,output,decode):
    """Keep all unselected video packets. Stream copy the mix by default."""
    output=output.resolve()
    require(output.suffix.lower()=='.mp4' and output not in [audio.resolve(),BUILD/'original.mp4']
            and not any(output.is_relative_to(x) for x in [ASSETS,PROJECT,BUILD/'shots']),
            'Choose a new MP4 path outside the source assets')
    output.parent.mkdir(parents=True,exist_ok=True)
    # The concat file only contains controlled relative paths to assets/ or build/.
    # No FFmpeg filename escaping is needed, even if the parent path has quotes.
    lines = ['ffconcat version 1.0']
    for i in range(COUNT):
        src = ('build' if i in use else 'assets') + f'/shots/{i:02}.mp4'
        require((ROOT/src).is_file(), f'Missing {src}. Render it first.')
        if i in use:
            packet_check(ROOT/src,FRAMES)
        lines += [f"file '../{src}'",'duration 7.500000']
    playlist=BUILD/'timeline.ffconcat'
    playlist.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    stream = next(t for t in probe(audio)['streams'] if t['codec_type']=='audio')
    require(abs(float(stream['duration'])-180)<.002 and stream['channels']==2 and
            int(stream['sample_rate'])==48000, 'Use 180 s of 48 kHz stereo audio')
    acodec=['-c:a','copy'] if stream['codec_name']=='aac' else ['-c:a','aac','-b:a','256k']
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        tempout=Path(temp)/output.name
        sp.run(FF+['-f','concat','-safe','0','-i',str(playlist),'-i',str(audio),
              '-f','ffmetadata','-i',str(PROJECT/'chapters.ffmeta'),'-map','0:v','-map','1:a:0',
              '-map_metadata','2','-map_chapters','2','-c:v','copy']+acodec+
              ['-video_track_timescale','15360','-movflags','+faststart',str(tempout)],check=True)
        verify(tempout,decode)
        tempout.replace(output)
    print(output)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='show the 24 timeline slots')
    v=sub.add_parser('verify',help='check clocks, frame count, channels and chapters')
    v.add_argument('file',type=Path)
    v.add_argument('--decode',action='store_true',help='also decode all audio and video')
    r=sub.add_parser('render',help='render specified IDs 0..23 into build/shots')
    r.add_argument('ids',type=int,nargs='*')
    r.add_argument('--all',action='store_true')
    modes=r.add_mutually_exclusive_group()
    modes.add_argument('--preview',action='store_true',help='960x540 proof with original audio')
    modes.add_argument('--still',action='store_true',help='one full HD frame per shot at 2 s')
    r.add_argument('--depth-dir',type=Path,default=ASSETS/'depth')
    e=sub.add_parser('edit',help='mux a new cut without modifying the archive')
    which=e.add_mutually_exclusive_group()
    which.add_argument('--use',nargs='+',type=int,default=[],help='IDs of newly rendered clips')
    which.add_argument('--all',action='store_true',help='use 24 newly rendered clips')
    e.add_argument('--audio',type=Path,default=ASSETS/'mix.m4a')
    e.add_argument('--output',type=Path,default=BUILD/'edit.mp4')
    e.add_argument('--decode',action='store_true')
    a=ap.parse_args()
    if a.command=='verify':
        verify(a.file,a.decode)
        return
    rows=read_shots()
    BUILD.mkdir(exist_ok=True)
    if a.command=='list':
        for r in rows:
            print(f"{r['id']}  {r['from_s']:>5}s  {r['kind']:4}  {r['description']}")
        return
    ids=list(range(COUNT)) if a.all else (a.ids if a.command=='render' else a.use)
    require(all(0<=n<COUNT for n in ids) and len(set(ids))==len(ids),'Use unique IDs from 0 to 23')
    if a.command=='edit':
        edit(ids,a.audio,a.output,a.decode)
    else:
        require(ids and not (a.all and a.ids),'Use IDs or --all')
        binary=build_renderer()
        for i in ids:
            render(binary,rows[i],a.depth_dir,preview=a.preview,still=a.still)


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,KeyError,StopIteration,sp.CalledProcessError) as exc:
        sys.exit(f'winter: {exc or "missing stream"}')

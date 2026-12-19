"""Render the approved lyric edit from art-directed keyframes and timed source lyrics."""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import math
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont
from camera_plan import shots, CURVES, DURATION, MASTER_DURATION, END_CARD_IN, END_CARD_FULL
from camera_plan import WRITE_IN, WRITE_LAND, READ_IN, READ_LAND, CARE_IN, CARE_LAND

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'References'
AUDIO = ROOT / 'audio-final.m4a'
NEW = ROOT / 'output' / 'Skynet-Elf-Cut.mp4'
W, H, FPS = 1920, 1080, 24
FRAMES = math.ceil(DURATION * FPS)
AUDIO_FILTER = f"atrim=duration={MASTER_DURATION},apad=whole_dur={DURATION}"
FONTS = Path('/System/Library/Fonts/Supplemental')

def seconds(stamp):
    hh, mm, ss = stamp.replace(',', '.').split(':')
    return 3600*int(hh) + 60*int(mm) + float(ss)
captions = []
for block in (ROOT / 'Lyrics.srt').read_text().strip().split('\n\n'):
    _, times, words = block.split('\n',2)
    a, b = map(seconds,times.split(' --> '))
    captions.append((a,b,words))
def font(name,size):
    return ImageFont.truetype(str(FONTS/name),size)
@lru_cache(None)
def caption_layer(words):
    height = 176
    layer = Image.new('RGBA',(W,height))
    pen = ImageDraw.Draw(layer)
    for y in range(height):
        pen.line((0,y,W,y),fill=(8,12,18,round(148*math.sin(y/height*math.pi/2)**1.6)))
    pen.text((W//2,height-92),words,font=font('Trebuchet MS Bold.ttf',59),anchor='mm',
             fill='#fff6dc',stroke_width=3,stroke_fill='#1a1918')
    return layer
def title_layer():
    # Same family, baseline, point size, and color throughout. Only Skynet changes weight.
    layer = Image.new('RGBA',(W,285)); pen = ImageDraw.Draw(layer)
    for y in range(layer.height):
        pen.line((0,y,W,y),fill=(13,17,20,round(180*math.sin(y/layer.height*math.pi/2)**1.4)))
    regular=font('Georgia.ttf',82); bold=font('Georgia Bold.ttf',82)
    prefix='It’s beginning to look a lot like '; word='Skynet'
    length=pen.textlength(prefix,font=regular)
    x=(W-length-pen.textlength(word,font=bold))/2
    for text,offset,face in [(prefix,x,regular),(word,x+length,bold)]:
        pen.text((round(offset),178),text,font=face,anchor='ls',fill='#fff1ce',stroke_width=1,stroke_fill='#342c26')
    return layer
TITLE = title_layer()
@lru_cache(None)
def get_art(key):
    path=ART/(key+'.png')
    with Image.open(path) as im:
        return im.convert('RGB')
def ease(f):
    f=max(0,min(1,f));return f*f*(3-2*f)
def desk_ease(f):
    # Short ramps keep the speed down in the middle of the one-beat pan.
    f=max(0,min(1,f))
    ramp=.20
    if f>1-ramp:
        return 1-desk_ease(1-f)
    if f<ramp:
        return f*f/(2*ramp*(1-ramp))
    return (f-ramp/2)/(1-ramp)
def camera(keys,t):
    for first,last in zip(keys,keys[1:]):
        if t<=last[0]:
            if first[1:] == last[1:]:
                return first[1:]
            timing=desk_ease if first[0] in (WRITE_IN,READ_IN,CARE_IN) else ease
            u=timing((t-first[0])/(last[0]-first[0]))
            guide=CURVES.get(first[0])
            if guide is None:
                points=[(1-u,first[1:]), (u,last[1:])]
            else:
                points=[((1-u)**2,first[1:]), (2*u*(1-u),guide), (u*u,last[1:])]
            # Ease the projected image on screen. Interpolating crop width
            # directly makes the tight end of a large zoom move much faster.
            scale=dx=dy=0.0
            for weight,(x,y,width) in points:
                k=weight/width
                scale+=k
                dx+=x*k
                dy+=y*k
            return dx/scale, dy/scale, 1/scale
    return keys[-1][1:]
def crop(key,pos):
    im=get_art(key); x,y,span=pos; sw,sh=im.size; cw=sw*span; ch=cw*H/W
    # Normalize to the exact 16:9 aperture, including on 1672 × 941 stills.
    full_h=sw*H/W
    left=max(0,min(x*sw-cw/2,sw-cw))
    top=(sh-full_h)/2 + max(0,min(y*full_h-ch/2,full_h-ch))
    # Fractional crop coordinates keep slow zooms smooth at 24 fps.
    return im.resize((W,H), Image.Resampling.LANCZOS,
                     box=(left,top,min(sw,left+cw),min(sh,top+ch)))


def picture(key,keys,t):
    # Sample a 90-degree shutter on the desk moves before adding lyrics.
    if key=='003-memos' and (WRITE_IN<t<WRITE_LAND or READ_IN<t<READ_LAND or CARE_IN<t<CARE_LAND):
        def exposure(center, duration, depth):
            if not depth:
                return crop(key,camera(keys,center))
            a=exposure(center-duration/4, duration/2, depth-1)
            b=exposure(center+duration/4, duration/2, depth-1)
            return Image.blend(a,b,.5)
        return exposure(t,.25/FPS,4 if READ_IN<t<READ_LAND else 3)
    return crop(key,camera(keys,t))


starts = [keys[0][0] for _,keys in shots]
black = Image.new('RGB',(W,H))


def frame(t):
    index=bisect_right(starts,t)-1
    key,keys=shots[index]
    im=picture(key,keys,t)
    if END_CARD_IN <= t < END_CARD_FULL:
        previous,points=shots[index-1]
        wide=crop(previous,camera(points,t))
        im=Image.blend(wide,im,ease((t-END_CARD_IN)/(END_CARD_FULL-END_CARD_IN)))
    if .3<t<13.10:
        f=min(1,(t-.3)/.65,(13.10-t)/.7)
        alpha=TITLE.getchannel('A')
        im.paste(TITLE,(0,H-TITLE.height),alpha if f>=1 else alpha.point(lambda a:round(a*f)))
    for a,b,words in captions:
        if a<=t<b:
            layer=caption_layer(words)
            im.paste(layer,(0,H-layer.height),layer)
            break
    if t<.8:
        im=Image.blend(black,im,t/.8)
    return im


def render_frame(i):
    # Sample at the frame midpoint so each cut is rounded to the nearest frame.
    return frame((i+.5)/FPS).tobytes()


def render(output=NEW):
    if output.exists():
        raise FileExistsError(f"Choose a new output filename. {output} already exists.")
    # Shot-list.md defines the sequence. Filename order can differ.
    if sorted(k for k,_ in shots) != sorted(p.stem for p in ART.glob('0*.png')):
        raise ValueError("Check the numbered references against camera_plan.py")
    duration=float(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=duration',
        '-of','csv=p=0',str(AUDIO)]))
    if abs(duration-MASTER_DURATION)>.001:
        raise ValueError("Audio duration changed. Review the shot and lyric timings.")
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','rgb24',
         '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-i',str(AUDIO),
         '-map','0:v','-map','1:a:0','-map_metadata','-1',
         '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
         '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
         '-c:v','libx264','-threads:v','5','-crf','16','-preset','fast',
         '-af',AUDIO_FILTER,'-c:a','aac','-b:a','320k',
         '-metadata','title=It’s beginning to look a lot like Skynet — Elf Cut',
         '-movflags','+faststart',str(output)]
    # Keep the number of full HD frames in memory bounded.
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc, ThreadPoolExecutor(4) as pool:
        pending=deque()
        for i in range(FRAMES):
            pending.append(pool.submit(render_frame,i))
            if len(pending)>=8:
                proc.stdin.write(pending.popleft().result())
            if i%(FPS*10)==0:
                print(f'{i//FPS}s / {DURATION}s',flush=True)
        for item in pending:
            proc.stdin.write(item.result())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Video encoding failed')
    print(f'Wrote {output} ({FRAMES} frames)')


if __name__=='__main__':
    render(Path(sys.argv[1]) if len(sys.argv)>1 else NEW)

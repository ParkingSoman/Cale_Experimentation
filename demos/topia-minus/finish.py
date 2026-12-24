"""Mux master and fit Discord version under 10,000,000 bytes."""
from subprocess import run
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
def ff(*args):
    run(['ffmpeg','-y','-v','error',*args],check=True)
name='Topia-Minus-v2'
ff('-i','qa/master-v2.mp4','-i','score.wav','-c:v','copy','-c:a','aac','-b:a','256k','-movflags','+faststart',name+'.mp4')
for rate in (1140,1070,990):
    for i in (1,2):
        ff('-i',name+'.mp4','-vf','scale=1280:720:flags=lanczos','-c:v','libx264','-preset','fast','-b:v',str(rate)+'k','-pass',str(i),'-passlogfile','qa/discord',*(['-an','-f','null','/dev/null'] if i==1 else ['-c:a','aac','-b:a','112k','-movflags','+faststart',name+'-Discord.mp4']))
    size=Path(name+'-Discord.mp4').stat().st_size
    print(size,flush=True)
    if size<10_000_000:break
assert size<10_000_000

"""Render a deterministic WebGL film with the Topia Playwright → MJPEG → x264 pipeline."""
import argparse,base64,subprocess,time,os
from pathlib import Path
from playwright.sync_api import sync_playwright
os.chdir(Path(__file__).resolve().parent)
parser=argparse.ArgumentParser()
parser.add_argument('--width',type=int,default=1920)
parser.add_argument('--sample',nargs='+',type=float)
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--end',type=int,default=60)
parser.add_argument('--name',default='master-v2')
args=parser.parse_args()
Path('qa').mkdir(exist_ok=True)
fps=24
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader','--allow-file-access-from-files','--disable-background-networking'])
    page=browser.new_page(viewport={'width':args.width,'height':args.width*9//16})
    errors=[]
    page.on('pageerror',lambda e: (print(e,flush=True),errors.append(str(e))))
    page.on('console',lambda msg: print(msg.text,flush=True) if msg.type=='error' else None)
    page.goto(Path('index.html').resolve().as_uri()+'?render='+str(args.width))
    page.wait_for_function('window.ready===true',timeout=12000)
    def jpg(t):
        data=page.evaluate('(t)=>{renderAt(t);return document.querySelector("canvas").toDataURL("image/jpeg",.96).split(",")[1]}',t)
        assert not errors,errors
        return base64.b64decode(data)
    start=time.monotonic()
    if args.sample:
        for t in args.sample:
            Path(f'qa/{t:05.2f}.jpg').write_bytes(jpg(t))
        print(len(args.sample)/(time.monotonic()-start),'fps')
    else:
        cmd=['ffmpeg','-y','-loglevel','error','-f','image2pipe','-vcodec','mjpeg','-framerate',str(fps),'-i','-','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:v','libx264','-preset','veryfast','-crf','15','-movflags','+faststart',f'qa/{args.name}.mp4']
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for i in range(args.start*fps,args.end*fps):
            proc.stdin.write(jpg(i/fps))
            if (i+1)%48==0:
                print('at', (i+1)/fps,'seconds',round((i+1-args.start*fps)/(time.monotonic()-start),2),'fps',flush=True)
        proc.stdin.close()
        assert proc.wait()==0
    browser.close()

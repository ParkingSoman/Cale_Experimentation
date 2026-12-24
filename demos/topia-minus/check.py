"""Check the delivery encodes and make an edit review sheet from actual decoded frames."""
import subprocess,json,os
from pathlib import Path
import wave
from PIL import Image,ImageDraw
os.chdir(Path(__file__).resolve().parent)
with wave.open('score.wav','rb') as sound:
    rate=sound.getframerate()
    assert sound.getnframes()==60*rate
    sound.setpos(rate*30)
    assert not any(sound.readframes(rate))
for file,width in [('Topia-Minus-v2.mp4',1920),('Topia-Minus-v2-Discord.mp4',1280)]:
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_streams','-show_format',file]))
    vid,aud=info['streams']
    assert vid['codec_name']=='h264' and vid['width']==width and vid['height']==width*9//16
    assert int(vid['nb_frames'])==1440 and vid['r_frame_rate']=='24/1'
    assert aud['codec_name']=='aac' and aud['channels']==2
    assert all(abs(float(s['duration'])-60)<.04 for s in (vid,aud))
    size=int(info['format']['size'])
    if width==1280:assert size<10_000_000
    print(file,size,'bytes',vid['duration'],aud['duration'])
    subprocess.run(['ffmpeg','-xerror','-loglevel','error','-i',file,'-f','null','-'],check=True)
times=[.5,3,7,9,12,15.4,16.78,18.9,21.6,23.4,25.6,28.4,30.9,33.3,35.7,37.5,40.2,42.3,43.98,45.5,48.5,50.68,52.3,56.2,57.2,58.9,59.85]
w,h=400,225
sheet=Image.new('RGB',(w*3,(h+18)*9),'#202124')
for i,t in enumerate(times):
    img=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',file,'-frames:v','1','-vf',f'scale={w}:{h}','-pix_fmt','rgb24','-f','rawvideo','-'])
    x,y=i%3*w,i//3*(h+18)
    sheet.paste(Image.frombytes('RGB',(w,h),img),(x,y))
    ImageDraw.Draw(sheet).text((x+6,y+h),str(t))
sheet.save('qa/review-v2.jpg',quality=94)

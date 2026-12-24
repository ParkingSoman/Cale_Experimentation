"""The Art of Subtraction. Topia Minus. Uses the local Topia v3 synthesis primitives."""
from scipy import signal
from pathlib import Path
import wave
import numpy as np

SR = 44100
TAU = 2 * np.pi
THEME = (62, 69, 76)


def frame(s):
    return round(s * SR)


def synthesize_soundtrack(out_wav: Path, duration_s: float = 60.0) -> None:
    """Render 44.1 kHz stereo PCM synced to the 60.0s film."""
    if not np.isfinite(duration_s) or frame(duration_s) < 2:
        raise ValueError("Duration must span at least two samples")
    size = frame(duration_s)
    mix = np.zeros((2, min(size, frame(60.0))), dtype='f')
    clock = np.arange(frame(16), dtype='f') / SR
    rng = np.random.default_rng(797)

    def put(at, y, amp, pan=0):
        i = frame(at)
        n = min(len(y), mix.shape[1] - i)
        if n > 0:
            for ch, side in enumerate((-1, 1)):
                mix[ch, i:i + n] += y[:n] * float(amp * (1 + side * pan) ** 0.5)

    def hz(k):
        return 440 * 2 ** ((k - 69) / 12)

    def note(a, k, length, amp, pan=0, attack=0.006, bow=False):
        if a >= duration_s:
            return
        t = clock[:frame(length)]
        p = TAU * hz(k) * t
        u = t / length
        env = np.minimum(t / attack, 1) * np.minimum((1 - u) * 4, 1)
        if bow:
            q = p + 0.18 * np.sin(t * 4 + k)
            y = np.sin(q) + 0.36 * np.sin(2 * q + 0.4) + 0.21 * np.sin(3 * q) + 0.09 * np.sin(5 * q)
            y += 0.51 * np.sin(1.0023 * p + 1.2)
            env *= 0.83 - 0.17 * np.cos(u * TAU)
        else:
            y = np.sin(p) + np.exp(-9 * u) * (0.46 * np.sin(p * 2.002) + 0.21 * np.sin(p * 4.016))
            env *= np.exp(-4 * u)
        put(a, env * y, amp, pan)

    def bed(a, end, keys, amp=0.30, attack=0.55):
        for i, k in enumerate(keys):
            note(a, k, end - a, amp / (1 + 0.31 * i), (0, -0.32, 0.38, -0.6, 0.56, -0.17, 0.2)[i % 7], attack, True)

    def theme(a, step, amp, shift=0, length=2.4):
        for i, k in enumerate(THEME):
            note(a + i * step, k + shift, length, amp, (0, -0.36, 0.36)[i])

    def air(a, length, amp, rate=780, rise=False, pan=0):
        if a >= duration_s:
            return
        t = clock[:frame(length)]
        u = t / length
        n = int(length * rate) + 2
        y = np.interp(t * rate, np.arange(n), rng.standard_normal(n)).astype('f')
        y += 0.085 * rng.standard_normal(len(t), dtype='f')
        y *= u * u if rise else np.exp(-4 * u)
        put(a, y * np.minimum(t / 0.003, 1) * np.minimum((1 - u) * 60, 1), amp, pan)

    def hit(a, amp=1.0, bass=38):
        t = clock[:frame(1.6)]
        p = TAU * (hz(bass) * t + 3.8 * (1 - np.exp(-38 * t)))
        put(a, (np.sin(p) + 0.3 * np.sin(2 * p)) * np.exp(-4 * t) * np.minimum(t * 300, 1), amp)
        air(a, 0.46, 0.13 * amp, 1800)

    def tap(a, k, pan=0, amp=0.42):
        air(a, 0.044, amp * 0.66, 12000, pan=pan)
        note(a, k - 24, 0.095, amp, pan, 0.001)
        note(a + 0.009, k, 0.58, amp * 0.76, pan, 0.002)

    def piano(a,key,level=.28,length=4,pan=0):
        # Stretched partials, dual strings, damped hammer and pedal resonance.
        t=clock[:frame(length)]
        p=TAU*hz(key)*t
        y=np.zeros_like(t)
        for i,vol in enumerate((1,.54,.27,.23,.1,.08,.042,.03),1):
            q=p*i*(1+.00008*i*i)
            y+=vol*(np.sin(q)+.38*np.sin(q*1.0017+.15))*np.exp(-t*(.86+i*.26))
        y*=np.minimum(t/.007,1)*np.minimum((length-t)/.45,1)
        put(a,y,level,pan)
        air(a,.06,.12*level,2900,pan=pan)
    def bow(a,end,k,level,pan,ramp=1):
        t=clock[:frame(end-a)]
        for i in range(4):
            ph=rng.uniform(0,TAU)
            base=TAU*hz(k)*rng.uniform(.996,1.004)*t
            q=base+.29*np.sin(t*5+ph)+.09*np.sin(t*29+ph)+ph
            y=sum(np.sin(h*q)*vol for h,vol in enumerate([1,.44,.30,.19,.11,.08,.05,.03],1))
            env=np.sin(np.minimum(t/ramp,1)*PI_2)**2*np.minimum((end-a-t)/.65,1)
            put(a,env*y*(.82+.18*np.sin(t*3+ph)),level*.42,pan+(.16 if i%2 else -.16))
    def orchestra(a,end,keys,amp,ramp=1):
        for i,k in enumerate(keys):
            bow(a,end,k,amp/(1+.18*i),(-.33,.08,.37,-.62,.56,-.04)[i%6],ramp)
    def metal(a,amp=.22,pan=0):
        air(a,.034,amp*.51,16000,pan=pan)
        air(a,.09,amp*.53,2600,pan=pan)
        for k,d,v in [(43,.135,1),(69,.063,.38),(86,.1,.19),(99,.28,.05)]:
            note(a,k,d,amp*v,pan,.0015)
    def sweep(a,b,amp):
        air(a,b-a,amp,530,True,-.65)
        air(a+(b-a)*.54,(b-a)*.46,.38*amp,2800,True,.56)
        air(b,.76,.75*amp,420,pan=.47)
    PI_2=np.pi/2
    # A distant bowed resonance. Leave the first frames completely empty.
    air(.23,4.9,.027,780,True,-.55)
    air(.76,5.0,.029,350,pan=.38)
    bow(.54,6.8,38,.044,.1,3.6)
    bow(1.1,7.7,57,.024,-.5,3)
    note(1.27,88,5,.014,.5,.32)
    sweep(3.54,5,.082)
    orchestra(4.04,9.97,[26,38,45,53,64],.135,2.5)
    piano(5.26,57,.125,4,-.32)
    piano(6.68,62,.11,3,.32)
    piano(8.32,64,.16,3)
    sweep(8.5,10,.245)
    # First impact. Slow low pulses with irregular mechanical overtones.
    hit(10,1.24,29)
    orchestra(9.7,14.85,[26,38,45,53,57,64],.24,.53)
    orchestra(13.69,17.61,[34,41,50,57,62],.245,1.55)
    for i in range(14):
        a=10+.5*i
        note(a,38 if i<8 else 34,.56,.26 if i%2==0 else .14,0,.025)
        if i%4==0:metal(a,.16,-.22)
        if i in (1,2,5,9,11,13):metal(a+.33,.077,.4)
    for i in range(19):
        metal(10.1+i*.056,.105*(1-i/21),-.65+i*.07)
    piano(11.81,65,.15,4,.28)
    piano(14.25,62,.19,4,-.24)
    piano(14.88,57,.17)
    sweep(16.18,17,.22)
    hit(17,.83,33)
    orchestra(16.8,20.37,[33,40,52,57,62],.21,.68)
    for i in range(13):metal(17+i**1.38*.029,.085,.42-i*.061)
    sweep(19.15,19.7,.13)
    orchestra(19.33,24.35,[26,38,45,52,53,69],.218,1.4)
    for a,k,pan in [(19.74,50,-.4),(20.68,57,.24),(22.07,62,.35),(22.61,64,-.34)]:
        piano(a,k,.25,3,pan);metal(a,.145,pan)
    sweep(23.41,24.15,.28)
    hit(24.11,.78,26)
    air(24.28,3.7,.08,430)
    piano(24.92,69,.145,3,.3)
    # A single immense crescendo opening out into a vacuum.
    orchestra(24.38,27.96,[26,33,38,45,52,65],.268,3.2)
    orchestra(24.57,29.94,[22,34,41,50,57,64],.235,2.74)
    sweep(24.24,25,.155)
    for j in range(5):
        air(25+j*.36,1.0,.056,4600-j*640,True,(-1)**j*.56)
    sweep(26.22,27.38,.38)
    hit(27.38,1.45,29)
    hit(27.46,.48,38)
    for i in range(45):
        a=27.53+1.97*rng.random()
        metal(a,.112*(29.55-a),rng.uniform(-.86,.86))
    air(27.63,2.05,.23,1400)
    note(27.38,26,2.7,.33,0,.12,True)
    # Re-entry with one unaccompanied note. No rhythmic backing for the logic.
    piano(31.2,62,.28,5)
    piano(32.73,57,.155,4,-.37)
    air(33.88,.25,.096,1300)
    metal(34.48,.14)
    bow(34.71,42.7,38,.092,-.23,1.5)
    for j,k in enumerate((45,50,57,62,65)):
        metal(36.88+j*.46,.132,-.55+j*.26)
        note(36.88+j*.46,k,1.64,.12,-.55+j*.26)
    piano(39.14,64,.21,4,.18)
    sweep(40.68,41.28,.135)
    orchestra(41.05,45.36,[34,41,50,57],.108,1.5)
    orchestra(44.06,48.98,[31,38,50,57,62],.157,1.38)
    for a,pan in [(41.39,-.42),(41.57,.42),(43.19,0),(43.7,.25),(44.54,.32),(46.06,-.22),(47.18,0),(47.9,.45)]:
        metal(a,.224,pan)
    for a,k in [(41.56,62),(43.23,57),(44.62,65),(46.06,62),(47.32,57),(47.94,64)]:
        piano(a,k,.18,2.65)
    metal(49,.16)
    for i in range(6):metal(49.62+i*.06,.093,i*.045)
    sweep(50.69,51.19,.1)
    piano(51.26,50,.215,4,-.22)
    piano(51.79,57,.197,4,.3)
    piano(52.48,64,.2,4)
    orchestra(51.11,55.59,[33,45,52,57,64],.14,2.58)
    orchestra(53.01,59.92,[26,38,45,50,57,64],.23,3.87)
    sweep(53.88,54.8,.17)
    piano(54.99,62,.27,4,-.26)
    piano(56.03,69,.19,4,.32)
    sweep(56.56,57.51,.19)
    metal(57.46,.27)
    hit(57.52,.59,38)
    piano(57.59,66,.25,3,.12)
    piano(58.02,69,.19,2.72,-.27)
    piano(58.41,74,.178,1.5,.2)
    # A damped stereo hall, a clean second of silence and a soft peak ceiling.
    for channel in mix:
        t=clock[:frame(3.8)]
        impulse=rng.normal(size=len(t))*np.exp(-2.12*t)*np.minimum(t/.048,1)
        impulse[:frame(.034)]=0
        impulse=signal.sosfilt(signal.butter(2,4900,fs=SR,output='sos'),impulse)
        impulse/=np.linalg.norm(impulse)
        channel+=.245*signal.oaconvolve(channel,impulse)[:size]
    for a,b in [(30,31.17),(49.15,49.57)]:
        mix[:,frame(a-.36):frame(a)]*=np.linspace(1,0,frame(a)-frame(a-.36))**2
        mix[:,frame(a):frame(b)]=0
        mix[:,frame(b):frame(b+.022)]*=np.linspace(0,1,frame(b+.022)-frame(b))
    mix[:,-frame(.51):]*=np.linspace(1,0,frame(.51))**1.4
    mix=.84*np.tanh(mix*.79)
    assert np.isfinite(mix).all() and not mix[:,frame(30):frame(31)].any()
    with wave.open(str(out_wav),'wb') as out:
        out.setparams((2,2,SR,0,'NONE',''))
        out.writeframes((mix.T*32767).astype('<i2').tobytes())
    print('peak',np.max(abs(mix)),'rms',np.mean(mix**2)**.5)

if __name__=='__main__':
    synthesize_soundtrack(Path(__file__).with_name('score.wav'))

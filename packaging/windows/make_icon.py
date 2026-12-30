from pathlib import Path
from PIL import Image, ImageDraw
im=Image.new('RGBA',(480,480));d=ImageDraw.Draw(im)
d.rounded_rectangle((0,0,479,479),140,fill='#0F766E')
a=[(120,170),(240,100),(360,170),(360,310),(240,380),(120,310)]
for pts in [a+[a[0]],[a[0],(240,240),a[2]],[(240,240),a[4]]]:d.line(pts,fill='#dceaff',width=23)
for (x,y),r in zip(a+[(240,240)],[40,30,40,30,40,30,50]):
 d.ellipse((x-r,y-r,x+r,y+r),fill='#68f6cf' if r==50 else 'white')
im.save(Path('icon.ico'),sizes=[(k,k) for k in [16,20,24,32,40,48,64,128,256]])

"""Make an isolated host copy with a test-only starter deck. Normal training DLLs stay intact."""
from pathlib import Path
import shutil
import subprocess

host=Path(__file__).resolve().parent.parent/'src/SpireNet/host'
work=host/'out/rule-probe'
src=work/'fixture'
shutil.copytree(host/'LexNinja.Headless',src,dirs_exist_ok=True)
cards=src/'LexNinja2Code/Cards'
for name in ('StrikeNinja','DefendNinja'):
    f=cards/'Basics'/f'{name}.cs'
    f.write_text(f.read_text().replace(', 4, Order',', 1, Order'))
for name in ('HolyLittleStorm','NamiYoyo'):
    f=next(cards.rglob(name+'.cs'))
    f.write_text('using STS2RitsuLib.Interop.AutoRegistration;\n'+f.read_text().replace(
        'public class '+name+'()', '[RegisterCharacterStarterCard(typeof(Character.LexNinja2), 2, Order = 4)]\npublic class '+name+'()'))
f=cards/'Basics/YiCut.cs'
f.write_text(f.read_text().replace(', Order = 2',', 3, Order = 2'))
subprocess.run(['dotnet','build',str(src/'LexNinja.Headless.csproj'),'-c','Release',
                '-nodeReuse:false','-v:q','-p:ArtifactsPath='+str(work/'artifacts')],cwd=host,check=True)
shutil.copytree(host/'out/bin/SpireHost/release',work/'bin',dirs_exist_ok=True)
for ext in ('dll','pdb'):
    shutil.copy2(work/f'artifacts/bin/LexNinja.Headless/release/LexNinja2.{ext}',work/'bin')

"""用 edge-tts 重新生成24符文发音音频（校正后版本）"""
import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.chdir(os.path.dirname(os.path.dirname(__file__)))

# 每个符文：发音文本 + 文件名
# 发音文本 = 符文名 + "，读作" + 校正后的读音
RUNES = [
    ("Fehu", "FEH-hoo", "Fehu, pronounced FEH-hoo, like 'feh' as in fetch and 'hoo' as in who."),
    ("Uruz", "OO-rooz", "Uruz, pronounced OO-rooz, like 'oo' in moon and 'rooz' in rooster."),
    ("Thurisaz", "THOO-ree-sahz", "Thurisaz, pronounced THOO-ree-sahz, with a soft 'th' as in thorn."),
    ("Ansuz", "AHN-sooz", "Ansuz, pronounced AHN-sooz, like 'ahn' in father and 'sooz' in soothe."),
    ("Raidho", "RYE-dhoh", "Raidho, pronounced RYE-dhoh, like 'rye' the grain and 'dhoh' with a soft 'th' as in the."),
    ("Kenaz", "KEH-nahz", "Kenaz, pronounced KEH-nahz, like 'keh' in kettle and 'nahz' in gnarl."),
    ("Gebo", "GEH-bo", "Gebo, pronounced GEH-bo, like 'geh' in get and 'bo' in both."),
    ("Wunjo", "WOON-yo", "Wunjo, pronounced WOON-yo, like 'woon' in swoon and 'yo' in yoga."),
    ("Hagalaz", "HAH-gah-lahz", "Hagalaz, pronounced HAH-gah-lahz, like 'hah' in hot, 'gah' in gothic, and 'lahz' in logs."),
    ("Naudhiz", "NOW-thiz", "Naudhiz, pronounced NOW-thiz, like 'now' and 'this' but with a soft 'th'."),
    ("Isa", "EE-sah", "Isa, pronounced EE-sah, like 'ee' in see and 'sah' in saw."),
    ("Jera", "YARE-ah", "Jera, pronounced YARE-ah, like 'yare' in yard and 'ah' in far, with a Y sound."),
    ("Eihwaz", "AY-wahz", "Eihwaz, pronounced AY-wahz, like 'ay' in eye and 'wahz' in was."),
    ("Perthro", "PERTH-ro", "Perthro, pronounced PERTH-ro, like 'perth' in Perth and 'ro' in row."),
    ("Algiz", "AL-ghiz", "Algiz, pronounced AL-ghiz, like 'al' in altar and 'ghiz' with a soft g."),
    ("Sowilo", "SOH-wee-lo", "Sowilo, pronounced SOH-wee-lo, like 'soh' in soak, 'wee' and 'lo' in low."),
    ("Tiwaz", "TEE-wahz", "Tiwaz, pronounced TEE-wahz, like 'tee' in tea and 'wahz' in was."),
    ("Berkanan", "BER-kah-nan", "Berkanan, pronounced BER-kah-nan, like 'ber' in berry, 'kah' in car, and 'nan' in Nan."),
    ("Ehwaz", "EH-wahz", "Ehwaz, pronounced EH-wahz, like 'eh' in echo and 'wahz' in was."),
    ("Mannaz", "MAH-nahz", "Mannaz, pronounced MAH-nahz, like 'mah' in mantra and 'nahz' in gnarl."),
    ("Laguz", "LAH-ghooz", "Laguz, pronounced LAH-ghooz, like 'lah' in lava and 'ghooz' with a soft g."),
    ("Ingwaz", "ING-wahz", "Ingwaz, pronounced ING-wahz, like 'ing' in ring and 'wahz' in was."),
    ("Dagaz", "DAH-gahz", "Dagaz, pronounced DAH-gahz, like 'dah' in dark and 'gahz' in gothic."),
    ("Othala", "OH-thah-lah", "Othala, pronounced OH-thah-lah, like 'oh' in open and 'thah-lah' with a soft 'th'."),
]

VOICE = "en-GB-SoniaNeural"  # British English, clear academic tone

async def gen_one(name, phonetic, text):
    out = f"static/audio/{name}.mp3"
    # Remove old file
    if os.path.exists(out):
        os.remove(out)
    cmd = f'edge-tts --voice {VOICE} --text "{text}" --write-media {out}'
    print(f"  Generating {name} ({phonetic})...")
    proc = await asyncio.create_subprocess_shell(cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        print(f"  ❌ {name} failed: {stderr.decode()[:100]}")
    else:
        size = os.path.getsize(out)
        print(f"  ✅ {name} → {out} ({size} bytes)")

async def main():
    print(f"Generating {len(RUNES)} audio files with voice: {VOICE}")
    for name, phonetic, text in RUNES:
        await gen_one(name, phonetic, text)
    print("Done!")

if __name__ == "__main__":
    asyncio.run(main())

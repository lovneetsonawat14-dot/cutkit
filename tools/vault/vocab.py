"""Descriptor vocabularies for content tagging. Each phrase maps to a vault sub-family; the tagger embeds the phrases with the
same model as the media (CLAP text tower for audio, CLIP text tower for pictures) and labels each file by cosine similarity.
Contrast phrases (car horn, party horn, doorbell...) are there on purpose: they give the 'Horn 1.mp3 is a car horn' answer."""
SFX = {
 'braam': ['cinematic braam, huge brass horn blast', 'deep trailer horn hit', 'inception style low brass braam'],
 'impact': ['cinematic impact hit with boom', 'heavy punch impact', 'metal clang impact', 'body thud hit', 'trailer drum hit'],
 'drop': ['sub bass drop', 'deep boom low frequency', 'downlifter falling sweep'],
 'riser': ['tension riser building up', 'rising sweep uplifter', 'reverse cymbal riser', 'orchestral string crescendo'],
 'whoosh': ['fast whoosh swish passing by', 'dark heavy whoosh', 'air swoosh transition', 'sword swish'],
 'reverse': ['reversed sound suction', 'reverse reverb swell'],
 'glitch': ['digital glitch stutter', 'electrical static noise burst', 'radio signal interference', 'computer data beeps'],
 'ui': ['user interface click', 'notification ding', 'button pop', 'keyboard typing', 'mouse click'],
 'camera': ['camera shutter click', 'camera flash charge'],
 'ambience': ['desert wind ambience', 'dark ambient drone', 'rain ambience', 'room tone', 'crowd ambience', 'forest birds ambience'],
 'heartbeat': ['heartbeat thump'],
 'action': ['gunshot', 'explosion', 'fire crackling', 'sword clash', 'laser blast'],
 'foley': ['footsteps', 'paper rustle', 'glass shatter', 'water splash', 'cloth movement'],
 'meme': ['cartoon boing', 'funny meme sound effect', 'crowd laughing', 'airhorn meme', 'vine boom'],
 'voice': ['human speech talking', 'scream', 'whisper', 'choir vocal'],
 'not_sfx_carhorn': ['car horn honk', 'bicycle horn', 'party horn noisemaker', 'doorbell', 'phone ringtone', 'alarm siren'],
 'music_bed': ['music loop with melody', 'drum beat loop'],
}
MUSIC = {
 'epic': ['epic orchestral trailer music', 'heroic cinematic score'], 'dark': ['dark tense suspense score', 'horror atmosphere music'],
 'emotional': ['sad emotional piano', 'emotional strings'], 'phonk': ['phonk drift beat cowbell'], 'trap': ['trap beat 808'],
 'drill': ['drill beat sliding 808'], 'hiphop': ['boom bap hip hop beat'], 'synthwave': ['synthwave retro 80s'], 'edm': ['edm drop electronic dance'],
 'lofi': ['lofi chill beat'], 'rock': ['rock guitar band'], 'ambient': ['ambient pad soundscape'], 'funny': ['funny quirky cartoon music'],
 'latin': ['latin reggaeton beat'], 'world': ['middle eastern ethnic instruments', 'indian classical sitar'], 'hype': ['hype energetic sports music'],
}
VIDEO = {
 'lightleak': ['light leak overlay on black', 'lens flare on black background', 'anamorphic flare streak'],
 'film': ['film grain texture overlay', 'old film dust and scratches', 'film burn', 'vintage film frame border'],
 'smoke': ['smoke on black background', 'fog drifting', 'mist overlay'], 'fire': ['fire flames on black', 'sparks embers flying'],
 'particles': ['glitter particles on black', 'bokeh lights', 'floating dust particles'], 'glitch': ['digital glitch distortion', 'vhs tape noise', 'tv static'],
 'transition': ['ink transition', 'paint brush stroke transition', 'shape wipe transition', 'zoom blur transition', 'light flash transition'],
 'shapes': ['animated lines and circles', 'geometric shapes animation', 'neon line animation'], 'weather': ['rain falling', 'snow falling', 'lightning strike'],
 'paper': ['paper texture', 'torn paper'], 'greenscreen': ['green screen element', 'subject on green background'],
 'background': ['abstract motion background', 'gradient background loop', 'space nebula background'], 'stock': ['real footage of people', 'luxury car footage', 'city footage'],
 'meme': ['meme video clip', 'cartoon clip', 'reaction face'], 'text': ['animated text title', 'subscribe button animation'], 'hud': ['sci-fi hud interface', 'hologram ui'],
}
IMAGE = {'smoke': ['smoke png on transparent'], 'texture': ['grunge texture', 'paper texture', 'dust scratches texture'], 'light': ['light flare png', 'light rays'],
         'emoji': ['emoji icon'], 'icon': ['flat icon'], 'frame': ['photo frame border'], 'thumbnail': ['youtube thumbnail design'], 'sticker': ['cutout sticker png']}
FONT = {'condensed_bold': ['tall condensed bold sans serif headline font'], 'geometric_sans': ['clean geometric sans serif font'], 'grotesk': ['neutral grotesk sans font'],
        'serif_classic': ['classic serif book font'], 'serif_display': ['elegant high contrast display serif'], 'slab': ['slab serif font'],
        'script': ['handwritten script font', 'brush calligraphy font'], 'grunge': ['distressed grunge font', 'stencil military font'],
        'scifi': ['futuristic sci-fi techno font', 'wide extended futuristic font'], 'gothic': ['blackletter gothic font'], 'pixel': ['pixel bitmap font'],
        'comic': ['comic cartoon font'], 'decorative': ['decorative ornamental font'], 'mono': ['monospace code font'], 'nonlatin': ['arabic or chinese script font']}


# sfx and music are scored against ONE joint vocabulary: the catalogue's sfx/music split is itself name-based
# (BM PRODUCTORA impacts/swishes sit in a "music library" folder), so the content decides that too.
AUDIO = {**SFX, **{'music_' + k: v for k, v in MUSIC.items()}}

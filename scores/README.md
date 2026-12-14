# Scores

Run from the `nime27` folder, for example:

```
.venv\Scripts\python sing_score.py scores\aloha_oe.mxl
```

## Songs

| File | Song | Notes | Add to the command |
|---|---|---|---|
| `twinkle.musicxml` | Twinkle, Twinkle, Little Star | 42 | |
| `aloha_oe.mxl` | Aloha Oe (Liliuokalani) | 41 | |
| `schumann_aus_meinen_traenen.mxl` | Aus meinen Tränen sprießen, op. 48 no. 2 (R. Schumann) | 58 | `--voice de+f3` |
| `lift_every_voice.mxl` | Lift Every Voice and Sing (J. R. Johnson) | 96 | |
| `brahms_wiegenlied.mxl` | Wiegenlied, op. 49 no. 4 (Brahms) | 102 | `--voice de+f3` |
| `foster_jeanie.mxl` | Jeanie with the Light Brown Hair (Foster) | 180 | |

## Greek (`greek`): no words yet

These sing "la" until syllables are added under the notes in MuseScore. Then use `--voice el+f3`.

| File | Song | Notes |
|---|---|---|
| `syrtos_mykonos.musicxml` | Ήρθεν ο καλός μου | 88 |
| `syrtos_skopelos.musicxml` | Syrtos from Skopelos | 47 |

## Sources

- `aloha_oe`, `lift_every_voice`, `schumann_aus_meinen_traenen`, `foster_jeanie`: corpus included with music21.
- `brahms_wiegenlied`: OpenScore Lieder (CC0), https://github.com/OpenScore/Lieder, score lc5701612.
- `greek`: Greek Folk Music Dataset (CC BY 4.0, credit required), https://zenodo.org/records/15470305. Converted to MusicXML with MuseScore 4.

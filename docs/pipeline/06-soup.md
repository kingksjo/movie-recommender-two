# 6. Soup — One Paragraph Per Movie

**V1** (naive space-join):
```python
columns_to_soup = ["genres", "principal_names", "director_names",
                   "writer_names", "primaryTitle", "originalTitle"]
soup = " ".join(those 6)
```
Verbatim (`tt0002130`): `Adventure,Drama,Fantasy Salvatore Papa, Arturo Pirovano, Giuseppe de Liguoro, Giuseppe de Liguoro, ... Dante Alighieri  Dante Alighieri Dante's Inferno L'inferno` — dupes kept, directors mostly blank, double-spaces.

**V2** (cell 21, labeled, skips empties):
`Genres:` → `Title: X (year). Type: ...` → `Director:` → `Cast:` → `Writer:`.
Verbatim (`tt0000574`): `Genres: Action, Adventure, Biography. Title: The Story of the Kelly Gang (1906). Type: movie, 1900s, under 90 minutes. Director: Charles Tait. Cast: Elizabeth Tait, John Tait, Nicholas Brierley, Norman Campbell, Godfrey Cass.`

Avg ~34 words (6–74). `Original title:` only if different. Genres get `", "` spacing.

# What Makes an MLB All-Star?

Interactive companion to our MIT 5032 final project (University of Oklahoma). It uses 3,973 MLB hitter-seasons (2015–2024, 2020 excluded) to show which stats separate All-Stars and Silver Slugger winners from everyone else.

**Tabs**
- **How we did it**: data cleaning, predictors, class imbalance, model tuning, test-set metrics, confusion matrices, ROC curves
- **What stats matter**: award rate by OPS+ band, logistic-regression odds multipliers, decision-tree feature importance, the full depth-4 tree, and a scatter explorer for every season
- **Try your own stats**: enter a stat line (or load any real season) and get each award's predicted chance, the decision-tree path, and the most similar real seasons

**Files**
- `index.html`: the whole site (uses D3 from cdnjs)
- `data.json`: model coefficients, tree, metrics and every player-season, exported from the project notebook with scikit-learn (same split and `random_state=100`)

**Run locally**: `python -m http.server` in this folder, then open http://localhost:8000. Opening index.html directly will not load data.json.

**Deploy**: push both files to a repo, then Settings → Pages → deploy from the main branch.

Team: Eric Blanchard, Luke Wright, Thea Massi, Jesse Willbanks, Erin Perry, Sean Stroud. Data: Baseball-Reference.com via Kaggle (FernandezC, 2025).

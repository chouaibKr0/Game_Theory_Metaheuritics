# Modélisation du Jeu d'Allocation de Leaders sous Congestion dans une Évolution Différentielle Guidée par Leaders
> 
> 
> **1. Construction des leaders et des groupes (cadre algorithmique)**
> À chaque génération $t$, à partir d'une population de taille $NP$, on sélectionne $K$ leaders/exemplaires de niches $\mathcal{L}^{(t)} = \{L_1, \dots, L_K\}$ (par exemple via une sélection par rang/fitness avec filtrage par distance minimale afin d'éviter que les $K$ leaders ne soient collés au même point). Les $N = NP - K$ individus restants constituent les suiveurs, et chaque leader $k$ induit un groupe composé des suiveurs qui choisissent de le suivre.
> **2. Joueurs**
> Les joueurs sont les $N$ suiveurs (ou candidats non-leaders) à la génération $t$, notés $i \in \{1, \dots, N\}$.
> 
> 
> **3. Stratégies**
> Chaque joueur $i$ dispose du même ensemble de stratégies pures $S_i = \{1, \dots, K\}$, où la stratégie $s_i = k$ signifie que le joueur $i$ s'aligne sur le leader $L_k$ pour son étape de mutation à la génération $t$. Un profil stratégique $\mathbf{s} = (s_1, \dots, s_N) \in \{1, \dots, K\}^N$ induit la charge (nombre de suiveurs) associée à chaque leader $k$ :
> 
> 
> 
> $$n_k(\mathbf{s}) = \sum_{j=1}^{N} \mathbb{I}(s_j = k)$$
> 
> 
> 
> *(Lorsqu'un joueur $i$ évalue une déviation vers $k \neq s_i$, on considère la charge hors joueur $i$, notée $n_k(\mathbf{s}_{-i})$, plus $1$ s'il choisit $k$.)*
> **4. Fonctions de gain et normalisation**
> Pour éviter toute dépendance à l'échelle de la fonction objectif ou à la dimension, la qualité de chaque leader $k \in \{1, \dots, K\}$ est normalisée par son rang $r_k \in \{1, \dots, K\}$ (où $r_k = 1$ correspond au meilleur leader parmi les $K$) :
> 
> $$q_k = \frac{K - r_k + 1}{K} \in \left[\frac{1}{K}, 1\right]$$
> 
> 
> 
> Le gain d'un joueur $i$ choisissant la stratégie $k$ (étant donné les autres choix $\mathbf{s}_{-i}$) est défini par :
> 
> $$u_i(k, \mathbf{s}_{-i}) = \frac{q_k}{1 + \alpha \, \tilde{n}_k}$$
> 
> 
> 
> où $\tilde{n}_k$ est la charge associée à $k$ si le joueur $i$ le choisit ($\tilde{n}_k = n_k(\mathbf{s}_{-i}) + 1$ si $k \neq s_i$, et $n_k(\mathbf{s})$ si $k = s_i$), et $\alpha > 0$ est un paramètre de sensibilité à la congestion. Ce gain est borné dans $(0, 1]$ et sans dimension, ce qui facilite la comparaison entre problèmes et instances.
> 
> 
> **5. Concept de solution et règle de décision / mise à jour**
> Le concept de solution retenu pour le jeu d'étape à la génération $t$ est l'**équilibre de Nash en stratégies pures** (aucun suiveur ne peut améliorer strictement son gain en changeant seul de leader). Comme le gain dépend uniquement de la stratégie choisie $k$ et de la charge induite, le jeu relève d'un jeu de congestion singleton admettant une fonction potentielle de type Rosenthal ; des mises à jour en meilleure réponse (*best-response*) font croître le potentiel et convergent vers un équilibre de Nash pur du jeu d'étape.
> Concrètement, à la génération $t$, on effectue $M$ passes asynchrones de meilleure réponse sur les joueurs (dans un ordre aléatoire) :
> 
> $$s_i^{(new)} = \arg\max_{k \in \{1, \dots, K\}} u_i(k, \mathbf{s}_{-i})$$
> 
> 
> 
> avec un maximum de $M$ passes par génération (borne de rationalité / maîtrise du coût de calcul).
> 
> 
> **6. Ce que le jeu modifie concrètement dans l'algorithme**
> Dans une Évolution Différentielle classique, la mutation ne s'appuie pas sur un choix stratégique de leader parmi $K$ groupes. Ici, une fois les stratégies $\mathbf{s}$ déterminées, chaque suiveur $i$ (avec leader assigné $L_{s_i}$) génère un vecteur mutant guidé par $L_{s_i}$ :
> 
> 
> 
> $$v_i = x_i + F_{\text{lead}} \left(L_{s_i} - x_i\right) + F \left(x_{r_1} - x_{r_2}\right)$$
> 
> 
> 
> où $r_1, r_2$ sont tirés distinctement dans la population, et $F, F_{\text{lead}}$ sont les facteurs d'échelle. Le croisement binomial (paramètre $CR$) et la sélection gloutonne (remplacement si l'essai améliore ou égale la fitness) restent inchangés.
> 
> 
> **7. Justification du choix du modèle de jeu**
> L'hybridation avec un jeu de congestion répond directement au risque d'effondrement prématuré vers un unique leader : sans pénalité de congestion, tous les suiveurs tendent à se concentrer sur le meilleur leader, réduisant la diversité. La congestion modélise formellement la dilution de l'effort ou le recouvrement des recherches lorsqu'un groupe devient trop nombreux, tout en restant légère à calculer et en fournissant des métriques naturelles pour l'analyse (répartition des suiveurs par leader au fil des générations).

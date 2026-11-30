"""Curated diverse text passages and evaluation tasks for Inkling 2 Mini D_2027 counterfactual analysis."""

# Diverse passages (~100-180 tokens each) for measuring activations, cross-loop attention,
# next-token NLL, KL divergence, and top-1 agreement across domains.
EVAL_PASSAGES = [
    # --- General Prose / Encyclopedia / FineWeb-like ---
    {
        "id": "prose_ocean",
        "domain": "prose",
        "text": (
            "Deep-sea hydrothermal vents were first discovered in 1977 along the Galapagos Rift, "
            "more than two thousand meters below the surface of the Pacific Ocean. Before that "
            "expedition, marine biologists widely assumed that all complex ecosystems depended "
            "ultimately on sunlight and photosynthesis. Instead, researchers aboard the submersible "
            "Alvin observed dense colonies of giant tube worms, blind shrimp, and clams thriving "
            "around chimneys of superheated mineral-rich water. At the base of this food web sit "
            "chemosynthetic bacteria that oxidize hydrogen sulfide to fix carbon into organic molecules."
        ),
    },
    {
        "id": "prose_printing",
        "domain": "prose",
        "text": (
            "When Johannes Gutenberg assembled his movable-type printing press in Mainz around 1450, "
            "he combined several existing technologies into a single practical workflow: an alloy of "
            "lead, tin, and antimony that melted at low temperatures without shrinking, an oil-based "
            "ink that adhered cleanly to metal type, and a modified wooden screw press borrowed from "
            "winemaking. Within five decades, printing shops had spread to more than two hundred "
            "European cities, lowering the cost of books by an order of magnitude and accelerating "
            "the standardization of vernacular languages and scientific correspondence."
        ),
    },
    {
        "id": "prose_economics",
        "domain": "prose",
        "text": (
            "Central banks face a recurring trade-off when supply shocks push inflation upward while "
            "simultaneously slowing economic growth. Raising policy interest rates cools aggregate "
            "demand and anchors long-term inflation expectations, yet doing so risks deepening a "
            "contraction in employment and industrial output. Conversely, accommodating the price "
            "increase preserves short-run liquidity but can allow temporary cost spikes to become "
            "embedded in wage negotiations and multi-year pricing contracts."
        ),
    },
    {
        "id": "prose_architecture",
        "domain": "prose",
        "text": (
            "Roman concrete owed its remarkable longevity in marine environments to a chemical "
            "reaction between volcanic ash, quicklime, and seawater. Unlike modern Portland cement, "
            "which tends to degrade as saltwater corrodes embedded steel reinforcement, the "
            "pozzolanic mortar used in Roman harbors gradually crystallized interlocking plates of "
            "aluminum tobermorite inside microscopic cracks. Over centuries of wave exposure, this "
            "mineral growth actually strengthened seawalls and piers rather than weakening them."
        ),
    },
    {
        "id": "prose_neuroscience",
        "domain": "prose",
        "text": (
            "Grid cells in the medial entorhinal cortex fire at regular spatial intervals as an "
            "animal explores an open environment, forming a remarkably precise hexagonal lattice "
            "that spans the arena. Together with place cells in the hippocampus and head-direction "
            "cells in neighboring circuits, these neurons provide an internal coordinate system "
            "capable of path integration even in complete darkness. Different modules along the "
            "dorsoventral axis operate at distinct spatial scales, allowing the brain to represent "
            "both fine local geometry and broad navigational trajectories."
        ),
    },
    {
        "id": "prose_music",
        "domain": "prose",
        "text": (
            "Twelve-tone equal temperament divides an octave into twelve logarithmically equal "
            "semitones, each corresponding to a frequency ratio of the twelfth root of two. While "
            "this compromise makes every fifth slightly narrower than the pure 3:2 ratio and every "
            "major third noticeably wider than 5:4, it allows keyboard instruments to modulate freely "
            "through all twenty-four major and minor keys without sounding grossly out of tune. "
            "Earlier meantone temperaments prioritized pure thirds in common keys at the expense of "
            "harsh wolf intervals in distant tonalities."
        ),
    },
    {
        "id": "prose_astronomy",
        "domain": "prose",
        "text": (
            "Pulsars are rapidly rotating, highly magnetized neutron stars formed in the aftermath "
            "of core-collapse supernovae. Because their magnetic axes are typically misaligned with "
            "their rotational axes, narrow beams of electromagnetic radiation sweep across space "
            "like a cosmic lighthouse. Millisecond pulsars, spun up by accreting matter from a "
            "binary companion star, keep time with a stability rivaling atomic clocks, enabling "
            "astronomers to detect subtle spacetime distortions caused by passing low-frequency "
            "gravitational waves."
        ),
    },
    {
        "id": "prose_botany",
        "domain": "prose",
        "text": (
            "In temperate forests, deciduous trees prepare for winter well before the first hard "
            "frost arrives. Shortening daylight hours trigger hormonal shifts that halt chlorophyll "
            "production and initiate the reabsorption of nitrogen and phosphorus from aging leaves "
            "back into woody tissues. As the green pigment breaks down, yellow carotenoids already "
            "present in the leaf become visible, while newly synthesized anthocyanins produce deep "
            "crimson hues that may shield delicate cellular machinery from excess autumn sunlight."
        ),
    },
    # --- Code / Algorithms ---
    {
        "id": "code_dijkstra",
        "domain": "code",
        "text": (
            "import heapq\n\n"
            "def dijkstra(graph: dict[int, list[tuple[int, float]]], start: int) -> dict[int, float]:\n"
            "    dist = {start: 0.0}\n"
            "    heap = [(0.0, start)]\n"
            "    while heap:\n"
            "        d, u = heapq.heappop(heap)\n"
            "        if d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, weight in graph.get(u, []):\n"
            "            nd = d + weight\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(heap, (nd, v))\n"
            "    return dist\n"
        ),
    },
    {
        "id": "code_lru",
        "domain": "code",
        "text": (
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.store = {}\n\n"
            "    def get(self, key: str):\n"
            "        if key not in self.store:\n"
            "            return -1\n"
            "        val = self.store.pop(key)\n"
            "        self.store[key] = val\n"
            "        return val\n\n"
            "    def put(self, key: str, value) -> None:\n"
            "        if key in self.store:\n"
            "            self.store.pop(key)\n"
            "        elif len(self.store) >= self.capacity:\n"
            "            oldest = next(iter(self.store))\n"
            "            del self.store[oldest]\n"
            "        self.store[key] = value\n"
        ),
    },
    {
        "id": "code_segtree",
        "domain": "code",
        "text": (
            "class SegmentTree:\n"
            "    def __init__(self, arr: list[int]):\n"
            "        self.n = len(arr)\n"
            "        self.tree = [0] * (2 * self.n)\n"
            "        for i, v in enumerate(arr):\n"
            "            self.tree[self.n + i] = v\n"
            "        for i in range(self.n - 1, 0, -1):\n"
            "            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]\n\n"
            "    def update(self, idx: int, val: int) -> None:\n"
            "        pos = idx + self.n\n"
            "        self.tree[pos] = val\n"
            "        while pos > 1:\n"
            "            pos //= 2\n"
            "            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]\n\n"
            "    def query(self, left: int, right: int) -> int:\n"
            "        res = 0\n"
            "        l, r = left + self.n, right + self.n\n"
            "        while l < r:\n"
            "            if l & 1:\n"
            "                res += self.tree[l]\n"
            "                l += 1\n"
            "            if r & 1:\n"
            "                r -= 1\n"
            "                res += self.tree[r]\n"
            "            l //= 2\n"
            "            r //= 2\n"
            "        return res\n"
        ),
    },
    {
        "id": "code_transformer",
        "domain": "code",
        "text": (
            "import torch\n"
            "import torch.nn.functional as F\n\n"
            "def scaled_dot_product_attention(q, k, v, mask=None):\n"
            "    d_k = q.size(-1)\n"
            "    scores = torch.matmul(q, k.transpose(-2, -1)) / (d_k ** 0.5)\n"
            "    if mask is not None:\n"
            "        scores = scores.masked_fill(mask == 0, float('-inf'))\n"
            "    weights = F.softmax(scores, dim=-1)\n"
            "    return torch.matmul(weights, v), weights\n"
        ),
    },
    # --- Math / Multi-step Reasoning ---
    {
        "id": "math_primes",
        "domain": "math",
        "text": (
            "Theorem: There are infinitely many prime numbers.\n"
            "Proof: Suppose for the sake of contradiction that there are only finitely many primes, "
            "which we list as p_1, p_2, ..., p_n. Consider the integer N = (p_1 * p_2 * ... * p_n) + 1. "
            "Since N > 1, the fundamental theorem of arithmetic guarantees that N has at least one "
            "prime divisor q. If q were one of the listed primes p_i, then q would divide both N and "
            "the product p_1 * p_2 * ... * p_n, so q would also divide their difference N - (p_1 * ... * p_n) = 1, "
            "which is impossible because every prime satisfies q >= 2. Hence q is a prime not in our list, "
            "contradicting our assumption."
        ),
    },
    {
        "id": "math_algebra",
        "domain": "math",
        "text": (
            "Problem: A train travels from City A to City B at an average speed of 60 km/h and returns "
            "along the same route at 90 km/h. What is the average speed for the entire round trip?\n"
            "Solution: Let d be the one-way distance between City A and City B. The outbound leg takes "
            "t_1 = d / 60 hours, and the return leg takes t_2 = d / 90 hours. The total distance is 2d, "
            "and the total time is d/60 + d/90 = (3d + 2d)/180 = 5d/180 = d/36 hours. Therefore, the "
            "average speed is (2d) / (d/36) = 72 km/h, which is the harmonic mean of 60 and 90."
        ),
    },
    {
        "id": "math_combinatorics",
        "domain": "math",
        "text": (
            "Problem: How many 5-digit numbers have strictly increasing digits from left to right?\n"
            "Solution: Since the digits are strictly increasing, 0 cannot appear anywhere in the number "
            "(if it appeared, it would have to be the first digit, which is not allowed for a 5-digit number). "
            "Thus all five digits must be chosen from the set {1, 2, 3, 4, 5, 6, 7, 8, 9}. For any subset "
            "of 5 distinct digits from these 9 digits, there is exactly one way to arrange them in strictly "
            "increasing order. Therefore, the number of valid 5-digit numbers is C(9, 5) = 9! / (5! * 4!) = 126."
        ),
    },
    {
        "id": "math_eigen",
        "domain": "math",
        "text": (
            "Let A be a real symmetric n x n matrix with eigenvalues lambda_1, ..., lambda_n. "
            "To show that eigenvectors corresponding to distinct eigenvalues are orthogonal, suppose "
            "A v = lambda v and A w = mu w with lambda != mu. Taking the inner product of A v with w "
            "yields lambda (v^T w) = (A v)^T w = v^T A^T w = v^T A w = mu (v^T w), where we used "
            "symmetry A^T = A. Rearranging gives (lambda - mu)(v^T w) = 0. Since lambda != mu, we "
            "must have v^T w = 0, proving that v and w are orthogonal."
        ),
    },
    # --- Logic / Multi-hop Factual & Structured Tracking ---
    {
        "id": "logic_boxes",
        "domain": "logic",
        "text": (
            "There are four colored boxes lined up from left to right: red, blue, green, and yellow. "
            "Clue 1: The blue box is immediately to the right of the red box. "
            "Clue 2: The yellow box is at one of the two ends, and it is not next to the red box. "
            "Clue 3: The green box is between the blue box and the yellow box. "
            "From Clue 1, red and blue form an adjacent pair (Red, Blue). Since green is between blue "
            "and yellow, and yellow is at an end not adjacent to red, the unique order from left to right "
            "must be: Red, Blue, Green, Yellow."
        ),
    },
    {
        "id": "logic_state_track",
        "domain": "logic",
        "text": (
            "Alice starts with 12 apples, Bob starts with 7 apples, and Carol starts with 5 apples. "
            "First, Alice gives 4 apples to Bob, leaving Alice with 8 and giving Bob 11. "
            "Next, Bob gives 3 apples to Carol, so Bob now has 8 and Carol has 8. "
            "Then Carol gives 2 apples to Alice, bringing Alice to 10 and Carol to 6. "
            "Finally, Alice splits half of her current apples with Bob, so Alice gives 5 to Bob. "
            "At the end, Alice has 5 apples, Bob has 13 apples, and Carol has 6 apples."
        ),
    },
    {
        "id": "factual_science",
        "domain": "factual",
        "text": (
            "Key physical constants and historical milestones:\n"
            "1. The capital of Australia is Canberra, chosen in 1908 as a compromise between Sydney and Melbourne.\n"
            "2. The chemical symbol for tungsten is W, derived from the mineral wolframite.\n"
            "3. The Treaty of Westphalia was signed in 1648, ending the Thirty Years' War in Europe.\n"
            "4. Penicillin was discovered by Alexander Fleming in 1928 at St Mary's Hospital in London.\n"
            "5. The largest moon of Saturn is Titan, which possesses a dense nitrogen-rich atmosphere."
        ),
    },
    {
        "id": "factual_multi_hop",
        "domain": "factual",
        "text": (
            "Question: What is the currency of the country where the author of 'One Hundred Years of Solitude' was born?\n"
            "Reasoning: 'One Hundred Years of Solitude' was written by Gabriel Garcia Marquez. "
            "Gabriel Garcia Marquez was born in Aracataca, Colombia, in 1927. "
            "The official currency of Colombia is the Colombian peso (COP).\n"
            "Answer: Colombian peso."
        ),
    },
]

# Generation / exact-answer prompts (chat-formatted) to see qualitative & quantitative behavioral impact
GEN_PROMPTS = [
    {
        "id": "gen_math_multistep",
        "category": "math",
        "prompt": "A store sells notebooks for $4 each and pens for $1.50 each. Maya buys 7 notebooks and 6 pens, then gets a 10% discount on the total. How much does she pay? Give the final answer clearly.",
        "expected": "33.30",
    },
    {
        "id": "gen_logic_order",
        "category": "logic",
        "prompt": "Five friends (A, B, C, D, E) sit in a row from 1 to 5. A is immediately left of B. C is at position 5. D is between B and C. E is at position 1. List the seating order from 1 to 5.",
        "expected": "E, A, B, D, C",
    },
    {
        "id": "gen_code_trace",
        "category": "code",
        "prompt": "What does this Python snippet print? Reply with a short trace and the final output.\n```python\nx = [1, 2, 3, 4]\ny = [a * b for a, b in zip(x, x[::-1])]\nprint(sum(y))\n```",
        "expected": "20",
    },
    {
        "id": "gen_factual",
        "category": "factual",
        "prompt": "In two concise sentences, explain why Roman concrete resists seawater degradation better than modern reinforced Portland cement.",
        "expected": "tobermorite",
    },
    {
        "id": "gen_arithmetic",
        "category": "math",
        "prompt": "Compute 347 * 29 step by step and give the final integer.",
        "expected": "10063",
    },
    {
        "id": "gen_state_track",
        "category": "logic",
        "prompt": "Three cups A, B, C hold coins: A=10, B=5, C=8. Move 3 from A to B. Move 4 from C to A. Move half of B to C. How many coins are in A, B, and C now?",
        "expected": "A=11, B=4, C=8",
    },
]

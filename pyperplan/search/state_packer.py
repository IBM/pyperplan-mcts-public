
from dataclasses import dataclass
from pyperplan.task import Task, Facts

class Packer:
    def __init__(self, facts:Facts):
        self.lookup1 = sorted(facts) # fix order
        self.lookup2 = { f : (i//8, 1 << (i%8)) for i, f in enumerate(self.lookup1) }
        self.size = len(facts)
        self.bytelength = ( self.size // 8) + 1

    def pack(self, state:Facts) -> bytes:
        ba = bytearray(self.bytelength)
        for f in state:
            index, mask = self.lookup2[f]
            ba[index] |= mask
        return bytes(ba)

    def unpack(self, ba:bytes) -> Facts:
        state = set()
        for i, b in enumerate(ba):
            for j in range(8):
                if (b >> j) % 2 == 1:
                    state.add(self.lookup1[i*8+j])
        return frozenset(state)

    pass



if __name__ == "__main__":
    packer = Packer(frozenset(range(512)))

    import random
    state = frozenset([ random.choice(list(range(512))) for _ in range(10) ])
    print(state)
    ba = packer.pack(state)
    print(ba)
    unpacked_state = packer.unpack(ba)
    print(unpacked_state)



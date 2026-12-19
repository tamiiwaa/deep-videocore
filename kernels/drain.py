# flake8: noqa  (register and instruction names are injected by @qpu)
from videocore.assembler import qpu


@qpu
def kernel(asm):
    mov(r1, uniform)
    mov(r0, element_number)
    shl(r0, r0, 2)
    iadd(r1, r1, r0)
    ldi(r2, 0x5eed0000)
    iadd(r2, r2, element_number)
    mov(tmu0_s, r1)

    L.l1  # instruction 7
    nop(sig='load tmu0')
    isub(null, r4, r2)
    jzc_any(L.l1)
    nop()
    nop()
    nop()
    exit()

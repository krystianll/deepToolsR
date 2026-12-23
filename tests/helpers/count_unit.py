"""The count-unit BAM: one synthetic library holding every pair class."""

from tests.helpers.coverage import record, write_bam

LENGTH, MAPQ = 1000, 10
M50 = ((0, 50),)


def reads():
    return [
        record("p", 100, 130, 99, 80, cigar=M50),
        record("p", 130, 100, 147, -80, cigar=M50),
        record("q", 300, 450, 99, 200, cigar=M50),
        record("q", 450, 300, 147, -200, cigar=M50),
        record("m", 600, 650, 99, 100, mapq=0, cigar=M50),
        record("m", 650, 600, 147, -100, cigar=M50),
        # Dovetailed: the reverse mate starts left of the forward mate.
        record("d", 800, 820, 83, -70, cigar=M50),
        record("d", 820, 800, 163, 70, cigar=M50),
        record("s", 900, -1, 0, 0, mtid=-1, cigar=((0, 40),)),
    ]


def write_count_unit_bam(path):
    write_bam(path, reads(), (LENGTH,))
    return path

"""Tes untuk figure_i18n (hook savefig dan terjemahan teks)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.figure as mfig

from geoelectric_ml import figure_i18n as fi


def test_translate_text_exact_regex_multiline():
    mp = {"Frekuensi": "Frequency", "A\nB": "A-B", "x": "y"}
    assert fi.translate_text("Frekuensi", mp) == "Frequency"
    assert fi.translate_text("noise5", mp) == "Noise 5%"
    assert fi.translate_text("noise0\n(SVM, F1=0.5)", mp) == "Noise 0%\n(SVM, F1=0.5)"
    assert fi.translate_text("p\nx", mp) == "p\ny"
    assert fi.translate_text("tidak ada", mp) == "tidak ada"


def test_is_translatable_skips_numeric():
    assert not fi.is_translatable("0.25")
    assert not fi.is_translatable("$\\mathdefault{10^{2}}$")
    assert fi.is_translatable("Frekuensi")


def test_translate_and_restore_figure():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Garis")
    ax.set_xlabel("Frekuensi")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Satu", "Dua"])
    ax.legend()
    restore = fi.translate_figure(fig, {"Frekuensi": "Frequency", "Garis": "Line", "Satu": "One", "Dua": "Two"})
    fig.canvas.draw()
    assert ax.get_xlabel() == "Frequency"
    assert ax.get_legend().get_texts()[0].get_text() == "Line"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["One", "Two"]
    restore()
    fig.canvas.draw()
    assert ax.get_xlabel() == "Frekuensi"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Satu", "Dua"]
    plt.close(fig)


def test_savefig_hook_writes_en_variant(tmp_path):
    original = mfig.Figure.savefig
    fi._ORIGINAL_SAVEFIG = None
    try:
        fi.install_savefig_hook(mapping={"Frekuensi": "Frequency"})
        fdir = tmp_path / "figures"
        fdir.mkdir()
        fig, ax = plt.subplots()
        ax.set_xlabel("Frekuensi")
        fig.savefig(fdir / "a.png", dpi=50)
        assert (fdir / "a.png").exists() and (fdir / "en" / "a.png").exists()
        assert ax.get_xlabel() == "Frekuensi"
        assert "Frekuensi" in fi.INVENTORY["a.png"]
        plt.close(fig)
    finally:
        mfig.Figure.savefig = original
        fi._ORIGINAL_SAVEFIG = None

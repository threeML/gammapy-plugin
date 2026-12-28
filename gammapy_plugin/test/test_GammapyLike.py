import pytest
from astromodels.core.model import Model
from astromodels.functions import Powerlaw
from astromodels.sources import PointSource
from filelock import FileLock
from gammapy.modeling.models import FoVBackgroundModel, SkyModel

from gammapy_plugin.converter import AstromodelConverter
from gammapy_plugin.gammapy_like import GammapyLike
from gammapy_plugin.models.parameters import ParameterWrapped


def test_set_datasets_stacked(rxj_test_data):
    datasets = rxj_test_data
    gl_stacked = GammapyLike(name="stacked")
    gl_stacked.set_datasets(datasets.stack_reduce(name="stacked"), mode="stacked")
    gl_stacked.set_datasets(datasets.stack_reduce(name="stacked"), mode="individual")
    gl_stacked.set_datasets(datasets, mode="stacked")


def test_set_datasets_individual(rxj_test_data):
    gl_individual = GammapyLike(name="individual")
    gl_individual.set_datasets(rxj_test_data)


def test_set_datasets_list(rxj_test_data):
    gl_list = GammapyLike(name="list")
    datasets_list = [d for d in rxj_test_data]
    gl_list.set_datasets(datasets_list, mode="stacked")


def test_set_datasets_file(rxj_test_data, tmp_path_factory, worker_id):
    gl = GammapyLike(name="file")
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    fn = root_tmp_dir / "rxj.fits"
    with FileLock(str(fn) + ".lock"):
        if fn.is_file():
            gl.set_datasets(fn)
    gl_stacked = GammapyLike(name="file_stacked")
    with FileLock(str(fn) + ".lock"):
        if fn.is_file():
            gl_stacked.set_datasets(fn, mode="stacked")


def test_set_multiple_datasets(rxj_test_data):
    gl_multi_individual = GammapyLike(name="individual")
    gl_multi_individual.set_datasets(rxj_test_data)
    pl = Powerlaw()
    ps = PointSource(ra=0, dec=0, spectral_shape=pl, source_name="test")
    model = Model(ps)
    bkg_models = []
    for d in rxj_test_data:
        bkg_models.append(FoVBackgroundModel(name=f"{d.name}_bkg", dataset_name=d.name))
    gl_multi_individual.set_model(model)
    gl_multi_individual.set_background_models(bkg_models)
    for d in gl_multi_individual.datasets:
        assert len(d.models) == 2, f"Too many models in dataset {d.name}"
    key, nuisance_parameter = next(
        iter(gl_multi_individual._nuisance_parameters.items())
    )
    nuisance_parameter.value = 1.25
    gl_multi_individual._update_background_models()
    assert gl_multi_individual._background_parameter_targets[key].value == 1.25


def test_set_datasets_error():
    with pytest.raises(TypeError):
        gl_error = GammapyLike(name="error")
        gl_error.set_datasets(None)


def test_set_datasets_wrong_mode(rxj_test_data):
    gl_wrong_mode = GammapyLike("test")
    with pytest.raises(ValueError):
        gl_wrong_mode.set_datasets(rxj_test_data, mode="something_weird")


def test_set_sources():
    gl = GammapyLike(name="test")
    gl.set_sources()
    gl.set_sources(["test"])
    gl.set_sources("test")
    with pytest.raises(ValueError):
        gl.set_sources(GammapyLike("hehe"))


def test_set_background_models_init(rxj_test_data):
    bkg_models = {}
    for d in rxj_test_data:
        bkg_models[d.name + "_bkg"] = FoVBackgroundModel(
            name=d.name + "_bkg", dataset_name=d.name
        )
    GammapyLike(name="init_bkg", background_models=bkg_models)


def test_wrong_bkg_model():
    gl = GammapyLike(name="wrong_bkg")
    with pytest.raises(TypeError):
        gl.set_background_models("string")


def test_properties(rxj_test_data):
    bkg_models = {}
    for d in rxj_test_data:
        bkg_models[d.name + "_bkg"] = FoVBackgroundModel(
            name=d.name + "_bkg", dataset_name=d.name
        )
    gl = GammapyLike(name="init_bkg")
    gl.set_datasets(rxj_test_data, mode="individual")
    _ = gl.gammapy_model
    gl.set_background_models(list(bkg_models.values()))
    pl = Powerlaw()
    ps = PointSource(source_name="test", ra=0, dec=0, spectral_shape=pl)
    model = Model(ps)
    conv = AstromodelConverter(model)
    gl.set_model(model, conv)
    assert gl.model == model
    assert gl.astromodel_converter == conv
    assert gl.frame == "icrs"
    assert isinstance(gl.gammapy_model[0], SkyModel)


def test_number_of_data_points_respects_masks(crab_test_data):
    gl = GammapyLike(name="masked")
    gl.set_datasets(crab_test_data, mode="stacked")
    dataset = gl.datasets[0]
    n_bins = dataset.counts.data.size
    assert gl.get_number_of_data_points() == dataset.mask.data.sum()
    assert gl.get_number_of_data_points() < n_bins

    dataset.mask_safe = None
    dataset.mask_fit = None
    assert gl.get_number_of_data_points() == n_bins


def test_parameter_sync_does_not_write_back(crab_test_data):
    pl = Powerlaw()
    pl.piv.value = 1.45e9
    pl.piv.free = False
    model = Model(PointSource("crab", ra=83.633, dec=22.014, spectral_shape=pl))
    gl = GammapyLike(name="sync")
    gl.set_datasets(crab_test_data, mode="stacked")
    gl.set_model(model)

    writes = []
    original_sync = ParameterWrapped._sync_to_astromodels

    def record(self):
        writes.append(self.name)
        original_sync(self)

    ParameterWrapped._sync_to_astromodels = record
    try:
        pl.K.value = 2e-20
        gl.get_log_like()
    finally:
        ParameterWrapped._sync_to_astromodels = original_sync

    assert writes == []
    gp_k = gl.gammapy_model["crab"].spectral_model.parameters[pl.K.path]
    assert gp_k.value == pytest.approx(2e-20 * 1e9)

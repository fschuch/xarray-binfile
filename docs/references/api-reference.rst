API reference
==================

Package
-------

.. automodule:: xarray_binfile

The package re-exports, for ``from xarray_binfile import ...``:

- :class:`~xarray_binfile.read.ReadSpecs` and
  :class:`~xarray_binfile.read.ReadSpecsGetterProtocol`
- :class:`~xarray_binfile.read.RawBinaryEntrypoint`
- :class:`~xarray_binfile.write.WriteSpecs` and
  :class:`~xarray_binfile.write.WriteSpecsGetterProtocol`
- ``__version__`` and ``__version_tuple__``, the installed version

Importing it also registers the ``.binary_engine`` accessor on
:class:`xarray.Dataset` and :class:`xarray.DataArray`.

Read backend
------------

.. automodule:: xarray_binfile.read
   :members:
   :show-inheritance:
   :imported-members:
   :special-members: __call__


Write accessors
---------------

.. automodule:: xarray_binfile.write
   :members:
   :show-inheritance:
   :imported-members:
   :special-members: __call__


Conventions
-----------

.. automodule:: xarray_binfile.conventions
   :members:
   :show-inheritance:
   :imported-members:
   :special-members: __call__


Tutorial helpers
----------------

.. automodule:: xarray_binfile.tutorial
   :members:
   :show-inheritance:
   :imported-members:
   :special-members: __call__

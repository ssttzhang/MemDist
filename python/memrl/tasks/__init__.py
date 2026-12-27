"""Built-in task wrappers.

Import ALFWorld and WebShop wrappers from their concrete modules. Keeping the
package initializer dependency-free prevents one benchmark from importing the
other benchmark (or optional environment packages) during module discovery.
"""

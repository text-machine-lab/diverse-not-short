# diverse-not-short/setup.py

from setuptools import setup, find_packages

# --- Requirements Parsing Function ---
def get_install_requires(file_path):
    """
    Reads a requirements file, skips comments and lines with unsupported formats,
    and cleans entries to be suitable for install_requires.
    """
    requirements = []
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            # Skip comments, blank lines, and environment-specific lines
            if line.startswith('#') or not line or line.startswith(
                    ('platform:', 'created-by:')):
                continue

            # In your requirements.txt, lines look like:
            # package_name=version=source_info (e.g., accelerate=1.5.0=pypi_0)
            # setuptools install_requires expects: package_name==version or package_name>=version
            
            # Split by the first '=', which separates package/version from the source info.
            parts = line.split('=', 2) 
            if len(parts) >= 2:
                # Reconstruct as 'package_name==version'
                package_req = f"{parts[0]}=={parts[1]}"
                requirements.append(package_req)
            elif parts and len(parts) == 1:
                 # Handle cases like just 'setuptools' or 'setuptools==75.8.0' 
                 # where the '=py310h06a4308_0' is not present in the split
                 # If it looks like 'setuptools=75.8.0' it'll be split into ['setuptools', '75.8.0']
                 # and will be handled by the if len(parts) >= 2 block above.
                 # If it's something complex, this basic parser might fail.
                 # For the provided file, this logic should work.
                 if '==' in parts[0]:
                    requirements.append(parts[0])

    return requirements

# Get the dependencies from requirements.txt
install_dependencies = get_install_requires('requirements.txt')

setup(
    name='diverse-not-short',
    version='0.1.0',
    # Tells setuptools to look for packages in the 'src' directory
    packages=find_packages(where='src'), 
    # Maps the root of the distribution to the 'src' directory
    package_dir={'': 'src'},             
    
    # --- Dependencies and Metadata ---
    install_requires=install_dependencies,
    author='Vijeta Deshpande',
    description='Repository for boosting LLM reponse diversity with preference learning.',
    url='https://github.com/text-machine-lab/diverse-not-short',
)
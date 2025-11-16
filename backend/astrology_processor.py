import jyotishyamitra as jsm
from datetime import datetime

class AstroProcessor:
    """
    A wrapper class for the jyotishyamitra library to simplify
    Kundli data generation.
    """
    
    def get_kundli_data(self, birth_data: dict) -> dict:
        """
        Generates comprehensive Vedic astrology data from birth details.
        
        Args:
            birth_data (dict): A dictionary containing all required
                               birth parameters.
        
        Returns:
            dict: A comprehensive dictionary of astrological data.
        """
        try:
            # Clear any previous data
            jsm.clear_birthdata()

            # Step 1: Input all birth data parameters 
            # All inputs must be strings 
            jsm.input_birthdata(
                name=str(birth_data['name']),
                gender=str(birth_data['gender']),
                year=str(birth_data['year']),
                month=str(birth_data['month']),
                day=str(birth_data['day']),
                hour=str(birth_data['hour']),
                min=str(birth_data['min']),
                sec=str(birth_data.get('sec', '0')), # Seconds is optional
                place=str(birth_data['place']),
                longitude=str(birth_data['longitude']),
                lattitude=str(birth_data['latitude']), # Note: library uses 'lattitude' spelling
                timezone=str(birth_data['timezone'])
            )

            # Step 2: Validate the input data 
            validation_status = jsm.validate_birthdata()
            if "SUCCESS" not in validation_status:
                raise ValueError(f"Invalid birth data: {validation_status}")

            # Step 3: Get the validated birth data object 
            validated_data = jsm.get_birthdata()

            # Step 4: Generate the astrological data as a dictionary 
            # This is the "transformed" data for the LLM.
            astro_data = jsm.generate_astrologicalData(
                validated_data, 
                returnval="ASTRODATA_DICTIONARY"
            )

            if not astro_data:
                raise Exception("Failed to generate astrological data.")
                
            # Add current Dasha information for clarity
            # Note: This is a hypothetical function. You would parse
            # astro_data['Vimshottari'] to find the current dasha
            # based on today's date. For this v1, we will pass the whole
            # dasha table to the LLM to analyze.

            return astro_data

        except Exception as e:
            print(f"Error in AstroProcessor: {e}")
            # Re-raise to be caught by the API endpoint
            raise ValueError(f"Astrology Calculation Error: {e}")
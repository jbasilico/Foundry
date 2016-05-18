package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.util.ArgumentChecker;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

public class CatalogSensitiveMissingSampleGenerator {

	/** The data matrix used to detect collisions */
    protected transient Matrix dataExistsMatrix;

    /** the missing value, typically 0.0 */
    protected double missingValue;

    /** the total missing weight */
    protected double missingSampleWeight;

    /** number of missing samples */
    protected int missingSampleSize;
       
	/** the random generator */
    protected Random random;

    /** allow collisions when sampling missing items */
    protected boolean allowCollisions;

	private Map<Integer, List<Integer>> countryCatalogMap;

	private int itemOffset;
	private int historyOffset;
	private int itemIndexerSize;
	private int countryIndexerSize;
	private int countryOffset;	
	
	private int itemAudioOffset;	
	private int itemTextOffset;	
	private int languageIndexerSize;
	
	private Map<Integer, Set<Integer>> itemAudioMap;
	private Map<Integer, Set<Integer>> itemTextMap;
	
    public CatalogSensitiveMissingSampleGenerator(
                    final double missingValue,
                    final double missingSampleWeight,
                    final int missingSampleSize,
                    final Random random,
                    final boolean allowCollisions,
                    final Map<Integer, List<Integer>> countryCatalogMap,
                    final int itemOffset,
                    final int itemIndexerSize,
                    final int historyOffset,
                    final int countryIndexerSize,
                    final int countryOffset
                    )
    {
    	this(missingValue, missingSampleWeight, missingSampleSize, random, allowCollisions, 
    			countryCatalogMap, itemOffset, itemIndexerSize, historyOffset, countryIndexerSize, countryOffset,
    			0,0,0,null,null);
    }	
    
	public CatalogSensitiveMissingSampleGenerator(
            final double missingValue,
            final double missingSampleWeight,
            final int missingSampleSize,
            final Random random,
            final boolean allowCollisions,
            final Map<Integer, List<Integer>> countryCatalogMap,
            final int itemOffset,
            final int itemIndexerSize,
            final int historyOffset,
            final int countryIndexerSize,
            final int countryOffset,
            final int itemAudioOffset,
            final int itemTextOffset,
            final int languageIndexerSize,
            final Map<Integer, Set<Integer>> itemAudioMap,
            final Map<Integer, Set<Integer>> itemTextMap
            )
	{	
    	super();
        this.setMissingValue(missingValue);
        this.setMissingSampleWeight(missingSampleWeight);
        this.setMissingSampleSize(missingSampleSize);
        this.setRandom(random);
        
        this.setAllowCollisions(allowCollisions);
        this.setCountryCatalogMap(countryCatalogMap);
        this.setItemOffset(itemOffset);
        this.setItemIndexerSize(itemIndexerSize);
        this.setHistoryOffset(historyOffset);
        this.setCountryIndexerSize(countryIndexerSize);
        this.setCountryOffset(countryOffset);
        this.setItemAudioOffset(itemAudioOffset);
        this.setItemTextOffset(itemTextOffset);
        this.setLanguageIndexerSize(languageIndexerSize);
        this.setItemAudioMap(itemAudioMap);
        this.setItemTextMap(itemTextMap);
    }
    
    /**
     * Determines if the given user-item pair exists in the input data or if
     * it is missing.
     *
     * @param   userIndex
     *      The index for the user.
     * @param   itemIndex
     *      The index for the item.
     * @return
     *      True if the user-item pair is missing and false otherwise.
     */
    protected boolean isMissing(final int userIndex,
            final int itemIndex)
    {
        return this.dataExistsMatrix == null || this.dataExistsMatrix.getElement(userIndex,  itemIndex) == 0.0;
    }

    /**
     * Sets the value to use for missing entries.
     *
     * @param   missingValue
     *      The value to use for missing entries.
     */
    private void setMissingValue(
            final double missingValue)
    {
        this.missingValue = missingValue;
    }

    /**
     * Set the missing sample size
     *
     * @param missingSampleSize
     *      The missing sample size
     */
    private void setMissingSampleSize(final int missingSampleSize)
    {
        this.missingSampleSize = missingSampleSize;
    }

    /**
     * Sets the weight to use for missing entries.
     *
     * @param  missingSampleWeight
     *      The weight to use for missing entries. Cannot be negative.
     */
    private void setMissingSampleWeight(
            final double missingSampleWeight)
    {
        this.missingSampleWeight = missingSampleWeight;
    }

 // TODO: Improvements can be done to avoid wasted computation due to rejections.
    //      For example, a copy of the catalog object can be first created. From it, all titles the user played
    //      and titles that are already sampled can be removed.
    //NOTE FM vector is composed from following 8 subvectors with the last 4 subvectors being optional
    //itemHistorySubVector,itemSubVector,countrySubVector,day(size 1 subVector),audioHistorySubVector,textHistorySubVector,itemAudioSubVector,itemTextSubVector
    public List<InputOutputPair<? extends Vector, Double>> getMissingSamplesPerUser(  
    		InputOutputPair<? extends Vector, Double> positiveExample)
    {
    	int itemCount = this.itemIndexerSize;
    	Vector positiveVector = positiveExample.getFirst();
    	int countryIndex = 0;
    	for(int i = this.countryOffset; i < this.countryOffset + this.countryIndexerSize; i++) {
        	if(positiveVector.getElement(i)>0) {
        		countryIndex = i - this.countryOffset; 
        	}
        }
    	final List<Integer> catalog = countryCatalogMap.get(countryIndex);
    	//System.out.println(this.countryOffset + "," + this.countryIndexerSize + "," + countryIndex + "," + catalog.size());
        
    	final Set<Integer> positiveIndices = new LinkedHashSet<>();
        for(int i = this.itemOffset; i < this.itemOffset + this.itemIndexerSize; i++) {
        	int itemIndex = i - this.itemOffset;
        	if(positiveVector.getElement(i)>0) {
        		positiveIndices.add(itemIndex); 
        	}
        }
        for(int i = this.historyOffset; i < this.historyOffset + this.itemIndexerSize; i++) {
        	int itemIndex = i - this.historyOffset;
        	if(positiveVector.getElement(i)>0) {
        		positiveIndices.add(itemIndex); 
        	}
        }

        final Set<Integer> selectedIndices = new LinkedHashSet<>();

        // TODO - the following does not guarantee we will get the requested number of samples
        // It'd be better to move the for to a while to always return the right number of samples
        // But we'd need a reliable (and fast) way of checking that there is at least one negative
        // to sample.

        // Repeat more than missingSampleSize times in order to account for the cases where samples are rejected
        for (int i = 0; i < (this.missingSampleSize * 2); i++)
        {
            final int itemSubIndex = random.nextInt(catalog.size());
            final int itemIndex = catalog.get(itemSubIndex);

            // Rejecting duplicated negative sample
            if (selectedIndices.contains(itemIndex)) {
                continue;
            }
            // Rejecting because this is a positive play
            if (!allowCollisions && positiveIndices.contains(itemIndex)) {
                continue;
            }
            // Rejecting sample outside of itemCount
            if (itemIndex >= itemCount) {
                continue;
            }
            selectedIndices.add(itemIndex);
            if (selectedIndices.size() >= this.missingSampleSize) { break; }
        }
        final List<InputOutputPair<? extends Vector, Double>> missingSamples = new ArrayList<>(selectedIndices.size());

        final double weightPerMissingSample = missingSampleWeight / ((double)selectedIndices.size());
        for (int itemIndex: selectedIndices) {
            final double weightForThisSample; // TODO: use this
            weightForThisSample = weightPerMissingSample;
            Vector tmp = VectorFactory.getSparseDefault().createVector(positiveExample.getFirst().getDimensionality());
            //clone positive for everything other than itemIndex
            Vector input = positiveExample.getFirst();
            if(this.getItemAudioMap() == null || this.getItemTextMap()==null) {
	            input.forEachEntry((
	                    final int i,
	                    final double value) ->
	            {
	            	if(i < this.itemOffset || i >= this.itemOffset + this.itemIndexerSize) {
	        			tmp.set(i, value);
	            	} 
	            });
	            tmp.set(this.itemOffset + itemIndex, 1.0); // turn on negative item
	            
            } else {
            	input.forEachEntry((
	                    final int i,
	                    final double value) ->
	            {
	            	if(i < this.itemOffset || (i>= this.itemOffset + this.itemIndexerSize && i < this.itemAudioOffset)) {
	        			tmp.set(i, value);
	            	} 
	            });
            	tmp.set(this.itemOffset + itemIndex, 1.0); // turn on negative item
            	// set the audio for the negative item
            	final Set<Integer> itemAudio = this.itemAudioMap.get(itemIndex);
            	itemAudio.forEach((i) ->
            		{
            			double audioNormalizer = 1.0;
                    	if(itemAudio.size() > 0) {
                    		audioNormalizer = 1.0 / (double)itemAudio.size();
                    	}                    	
            			tmp.set(this.itemAudioOffset + i, audioNormalizer);
            		});
            	// set the text for the negative item
            	final Set<Integer> itemText = this.itemTextMap.get(itemIndex);
            	itemText.forEach((i) ->
            		{
            			double textNormalizer = 1.0;
                    	if(itemText.size() > 0) {
                    		textNormalizer = 1.0 / (double)itemText.size();
                    	}                    	
            			tmp.set(this.itemTextOffset + i, textNormalizer);
            		});
            }
            
            //System.out.println("positiveIndex, negativeIndex" + positiveIndex + "," + itemIndex);
                        
            InputOutputPair<? extends Vector, Double> negativeExample = DefaultInputOutputPair.create(tmp, this.missingValue);
            missingSamples.add(negativeExample);
            //new InputOutputPair<? extends Vector, Double>(userIndex, itemIndex, this.missingValue, weightForThisSample));
        }
        return missingSamples;
    }

    public Random getRandom() {
		return random;
	}

	public void setRandom(Random random) {
		this.random = random;
	}

	public boolean isAllowCollisions() {
		return allowCollisions;
	}

	public void setAllowCollisions(boolean allowCollisions) {
		this.allowCollisions = allowCollisions;
	}

	public double getMissingValue() {
		return missingValue;
	}

	public double getMissingSampleWeight() {
		return missingSampleWeight;
	}

	public int getMissingSampleSize() {
		return missingSampleSize;
	}

	public int getHistoryOffset() {
		return historyOffset;
	}

	public void setHistoryOffset(int historyOffset) {
		ArgumentChecker.assertIsNonNegative("historyOffset", historyOffset);				
		this.historyOffset = historyOffset;
	}
    
	public int getItemOffset() {
		return itemOffset;
	}

	public void setItemOffset(int itemOffset) {
		ArgumentChecker.assertIsNonNegative("itemOffset", itemOffset);		
		this.itemOffset = itemOffset;
	}

	public int getItemIndexerSize() {
		return itemIndexerSize;
	}

	public void setItemIndexerSize(int itemIndexerSize) {
		ArgumentChecker.assertIsPositive("itemIndexerSize", itemIndexerSize);		
		this.itemIndexerSize = itemIndexerSize;
	}

	public Map<Integer, List<Integer>> getCountryCatalogMap() {
		return countryCatalogMap;
	}

	public void setCountryCatalogMap(Map<Integer, List<Integer>> countryCatalogMap) {
		this.countryCatalogMap = countryCatalogMap;
	}

	public int getCountryOffset() {
		return countryOffset;
	}

	public void setCountryOffset(int countryOffset) {
		ArgumentChecker.assertIsNonNegative("countryOffset", countryOffset);
		this.countryOffset = countryOffset;
	}

	public int getCountryIndexerSize() {
		return countryIndexerSize;
	}

	public void setCountryIndexerSize(int countryIndexerSize) {
		ArgumentChecker.assertIsPositive("countryIndexerSize", countryIndexerSize);
		this.countryIndexerSize = countryIndexerSize;
	}

	public int getItemAudioOffset() {
		return itemAudioOffset;
	}

	public void setItemAudioOffset(int itemAudioOffset) {
		this.itemAudioOffset = itemAudioOffset;
	}

	public int getItemTextOffset() {
		return itemTextOffset;
	}

	public void setItemTextOffset(int itemTextOffset) {
		this.itemTextOffset = itemTextOffset;
	}

	public int getLanguageIndexerSize() {
		return languageIndexerSize;
	}

	public void setLanguageIndexerSize(int languageIndexerSize) {
		this.languageIndexerSize = languageIndexerSize;
	}

	public Map<Integer, Set<Integer>> getItemAudioMap() {
		return itemAudioMap;
	}

	public Map<Integer, Set<Integer>> getItemTextMap() {
		return itemTextMap;
	}

	public void setItemAudioMap(Map<Integer, Set<Integer>> itemAudioMap) {
		this.itemAudioMap = itemAudioMap;
	}

	public void setItemTextMap(Map<Integer, Set<Integer>> itemTextMap) {
		this.itemTextMap = itemTextMap;
	}

}
